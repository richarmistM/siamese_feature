import torch


def fit(train_loader, val_loader, model, loss_fn, optimizer, scheduler, n_epochs,
        cuda, log_interval, metrics=(), start_epoch=0, *, gallery_loader, save_path, best=-1., scaler_state=None):
    device = torch.device('cuda' if cuda else 'cpu')
    scaler = torch.amp.GradScaler('cuda', enabled=cuda)
    if cuda and scaler_state:
        scaler.load_state_dict(scaler_state)
    for epoch in range(start_epoch, n_epochs):
        model.train()
        for metric in metrics:
            metric.reset()
        total = torch.zeros((), device=device)
        for step, (images, labels) in enumerate(train_loader, 1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=cuda):
                features = model(images)
            # Mine hard pairs in float32 even under mixed precision.
            features = features.float()
            loss = loss_fn(features, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach()
            for metric in metrics:
                metric(features, labels, loss)
            if step % log_interval == 0 or step == len(train_loader):
                stats = ' '.join(f'{m.name()}={m.value():.2f}%' for m in metrics)
                print(f'Epoch {epoch+1}/{n_epochs} {step}/{len(train_loader)} '
                      f'loss={total.item()/step:.4f} {stats}', flush=True)

        accuracy = None
        if len(val_loader):
            val_loss, accuracy = validate(model, loss_fn, gallery_loader, val_loader, device)
            print(f'Val loss={val_loss:.4f}  1-NN={accuracy:.2f}%', flush=True)
        else:
            print('验证集为空，跳过验证，仅保存最新检查点')
        scheduler.step()
        improved = accuracy is not None and accuracy > best
        if improved:
            best = accuracy
        state = dict(epoch=epoch + 1, best_accuracy=best,
                     model_state_dict=model.state_dict(),
                     embedding_net_state_dict=model.state_dict(),
                     optimizer_state_dict=optimizer.state_dict(),
                     scheduler_state_dict=scheduler.state_dict(),
                     scaler_state_dict=scaler.state_dict())
        for path in [save_path, *([save_path.with_suffix('.best.pth')] if improved else [])]:
            temp = path.with_suffix(path.suffix + '.tmp')
            torch.save(state, temp)
            temp.replace(path)


@torch.inference_mode()
def validate(model, loss_fn, gallery_loader, val_loader, device):
    model.eval()
    gallery, targets = [], []
    for images, labels in gallery_loader:
        gallery.append(model(images.to(device, non_blocking=True)))
        targets.append(labels)
    gallery = torch.cat(gallery)
    targets = torch.cat(targets).to(device)
    correct = torch.zeros((), device=device)
    total_loss = torch.zeros((), device=device)
    for images, labels in val_loader:
        features = model(images.to(device, non_blocking=True))
        labels = labels.to(device, non_blocking=True)
        total_loss += loss_fn(features, labels)
        # Unit-length embeddings: maximum dot product equals nearest neighbour.
        predictions = targets[(features @ gallery.T).argmax(1)]
        correct += (predictions == labels).sum()
    return total_loss.item() / len(val_loader), 100 * correct.item() / len(val_loader.dataset)

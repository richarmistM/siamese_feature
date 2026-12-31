import csv
import sys
from pathlib import Path
from feature_engine import Engine, BEST, MODES, ROOT, RUN, name
from PySide6.QtCore import Qt, QThread, Signal, QTimer, QUrl
from PySide6.QtGui import QPixmap, QColor, QBrush, QPen, QDesktopServices, QIcon
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QHBoxLayout, QVBoxLayout, QFrame,
    QStackedWidget, QComboBox, QFileDialog, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QGraphicsScene, QGraphicsView, QMessageBox,
    QSizePolicy, QListWidget)

STYLE = """
QWidget {font:14px "Microsoft YaHei UI"; color:#182d42}
#window {background:#f1f5f9}
#rail {background:#102739}
#rail QLabel {color:#a5bfce}
#rail #brand {font: bold 22px "Segoe UI";color:white}
#rail QPushButton {background:transparent;color:#c8dae6;text-align:left;border:none;padding:14px 15px}
#rail QPushButton:checked {background:#214659;color:#85efda;font-weight:bold}
#rail QPushButton:hover {background:#244255}
#panel {background:white;border:1px solid #dce5ed;border-radius:14px}
QLabel#title {font-size:25px;font-weight:bold}
QLabel#head {font-size:16px;font-weight:bold}
QLabel#big {font-size:34px;font-weight:bold;color:#00766b}
QLabel#sub {font-size:13px;color:#566d81}
QLabel#photo {background:#eaf0f4;border-radius:9px}
QPushButton,QComboBox {background:white;padding:9px 14px;border:1px solid #cfdce6;border-radius:8px}
QPushButton:hover {background:#e7f5f4}
QPushButton#action {background:#00776b;color:white;border:none;font-weight:bold}
QPushButton#action:hover {background:#00665e}
QPushButton:disabled {color:#90a4af}
QTableWidget,QGraphicsView,QListWidget {background:white;border:1px solid #dce5ed;border-radius:8px;selection-background-color:#d5f3ec;selection-color:#153444}
QHeaderView::section {background:#e2ebf1;border:none;padding:10px;text-align:left}
QListWidget::item {padding:12px}
"""
EXT = {'.png','.jpg','.jpeg','.bmp','.webp'}
ALIGN = Qt.AlignmentFlag.AlignCenter


def text(s, style=''):
    w = QLabel(s)
    w.setTextFormat(Qt.TextFormat.PlainText)
    w.setObjectName(style)
    return w


def button(s, fn, primary=False):
    w = QPushButton(s)
    w.setCursor(Qt.PointingHandCursor)
    w.clicked.connect(lambda: fn())
    if primary:
        w.setObjectName('action')
    return w


def row(*widgets):
    layout = QHBoxLayout()
    layout.setSpacing(12)
    for w in widgets:
        if w is None:
            layout.addStretch()
        else:
            layout.addWidget(w)
    return layout


def panel():
    frame = QFrame()
    frame.setObjectName('panel')
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(20,18,20,18)
    layout.setSpacing(12)
    return frame,layout


def photo(height):
    w = text('', 'photo')
    w.setAlignment(ALIGN)
    w.setFixedHeight(height)
    w.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Fixed)
    return w


def table(cols):
    t = QTableWidget(0,len(cols))
    t.setHorizontalHeaderLabels(cols)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    t.verticalHeader().hide()
    t.setShowGrid(False)
    return t


class Job(QThread):
    progress = Signal(str)
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.error = ''

    def run(self):
        try:
            self.value = self.fn(self.progress.emit)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class Studio(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName('window')
        self.setWindowTitle('Siamese Feature  ·  设备状态识别')
        self.resize(1160,780)
        self.setMinimumSize(990,690)
        self.setAcceptDrops(True)
        self.setStyleSheet(STYLE)
        self.engine = self.worker = self.result = None
        self.batch = []
        self.demo_index = [45, 1]
        main = row()
        self.setLayout(main)
        main.setContentsMargins(0,0,0,0)
        rail = QFrame()
        rail.setObjectName('rail')
        rail.setFixedWidth(204)
        nav = QVBoxLayout(rail)
        nav.setContentsMargins(16,30,16,22)
        nav.setSpacing(8)
        nav.addWidget(text('  Siamese','brand'))
        nav.addWidget(text('   FEATURE   /   视觉识别','sub'))
        nav.addSpacing(30)
        self.pages = QStackedWidget()
        self.titles = ['图像识别','批量检测','特征空间','误判分析','模型管理']
        self.tabs = []
        for i,title in enumerate(self.titles):
            tab = button(f'0{i+1}     {title}',lambda i=i:self.go(i))
            tab.setCheckable(True)
            self.tabs.append(tab)
            nav.addWidget(tab)
        nav.addStretch()
        self.device = text('正在初始化')
        self.device.setWordWrap(True)
        nav.addWidget(self.device)
        nav.addWidget(text('ResNet18   /   128 维','sub'))
        main.addWidget(rail)
        body = QVBoxLayout()
        body.setContentsMargins(18,25,30,18)
        body.setSpacing(18)
        main.addLayout(body,1)
        self.title = text('','title')
        self.mode = QComboBox()
        self.mode.addItems(MODES)
        body.addLayout(row(self.title,None,self.mode))
        body.addWidget(self.pages,1)
        self.status = text('启动中…','sub')
        self.status.setWordWrap(True)
        body.addWidget(self.status)
        self.recognition()
        self.batches()
        self.space()
        self.mistakes()
        self.models()
        self.mode.currentIndexChanged.connect(self.switch_mode)
        self.go(0)
        QTimer.singleShot(0,lambda:self.load(BEST))

    def page(self):
        w = QWidget()
        self.pages.addWidget(w)
        l = QVBoxLayout(w)
        l.setContentsMargins(0,0,0,0)
        l.setSpacing(15)
        return l

    def go(self,i):
        self.pages.setCurrentIndex(i)
        self.title.setText(self.titles[i])
        for j,t in enumerate(self.tabs):
            t.setChecked(i==j)
        self.mode.setVisible(i<3)
        self.mode.setEnabled(bool(self.engine) and (i!=1 or not self.batch))
        for j in range(4):
            self.tabs[j].setEnabled(self.engine is not None)
        if self.engine:
            self.status.setText('当前模型   '+self.engine.path.name+'   /   '+self.engine.device)
        if i==3:
            self.preview(self.error_list.currentRow())
        if i==1 and self.batch:
            self.mode.setCurrentIndex(self.batch[0]['mode'])
        if i==0 and self.result and self.result['mode']!=self.mode.currentIndex():
            self.demo()
        if i==2 and self.engine:
            self.plot()

    def run(self,fn,done):
        if self.worker:
            return
        self.setEnabled(False)
        self.status.setText('处理中…')
        self.worker = Job(fn)
        self.worker.progress.connect(self.status.setText)
        def finish():
            job,self.worker = self.worker,None
            self.setEnabled(True)
            job.deleteLater()
            if job.error:
                self.status.setText('操作失败 · '+job.error[:120])
                self.go(4 if not self.engine else self.pages.currentIndex())
                QMessageBox.warning(self,'操作失败',job.error)
                return
            self.status.setText('就绪   /   '+self.engine.path.name if self.engine else '就绪')
            done(job.value)
        self.worker.finished.connect(finish, Qt.QueuedConnection)
        self.worker.start()

    def closeEvent(self,event):
        if self.worker:
            self.status.setText('正在处理，请等待任务完成后关闭')
            event.ignore()
        else:
            super().closeEvent(event)

    def load(self,path):
        def ready(engine):
            self.engine = engine
            self.device.setText('●  '+engine.device.replace('NVIDIA GeForce ',''))
            self.current.setText(str(path))
            self.status.setText('模型已就绪   /   '+Path(path).name)
            self.result = None
            self.go(0)
            self.demo()
        self.run(lambda report:Engine(path,report),ready)

    def recognition(self):
        l = self.page()
        top = row()
        l.addLayout(top,1)
        a,left = panel()
        b,right = panel()
        top.addWidget(a,5)
        top.addWidget(b,6)
        left.addLayout(row(text('待识别图片','head'),None,button('换一张示例',self.demo)))
        self.input = photo(200)
        left.addWidget(self.input)
        self.file = text('拖入图片，或点击下方按钮','sub')
        self.file.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        left.addWidget(self.file)
        left.addWidget(button('打开图片',self.open_files,True))
        right.addWidget(text('识别结果','head'))
        self.pred = text('—','big')
        right.addWidget(self.pred)
        self.details = text('加载中…')
        self.details.setWordWrap(True)
        right.addWidget(self.details)
        self.truth = text('','sub')
        right.addWidget(self.truth)
        right.addStretch()
        warning = text('仅供辅助判断。模型会从当前类别中选出一个结果，请人工核验陌生图片。','sub')
        warning.setWordWrap(True)
        right.addWidget(warning)
        c,lower = panel()
        lower.addLayout(row(text('相似图片  ·  Top 5','head'),None,text('余弦相似度，非置信度','sub')))
        self.neighbors = []
        strip = row()
        for i in range(5):
            box = QVBoxLayout()
            pic = photo(108)
            label = text('')
            label.setAlignment(ALIGN)
            box.addWidget(pic)
            box.addWidget(label)
            strip.addLayout(box,1)
            self.neighbors.append((pic,label))
        lower.addLayout(strip)
        l.addWidget(c)

    def display(self,w,p,width):
        pix = QPixmap()
        pix.loadFromData(self.engine.read(p))
        w.setPixmap(pix.scaled(width,w.height(),Qt.KeepAspectRatio,Qt.SmoothTransformation))
        w.setToolTip(p)

    def switch_mode(self):
        if self.pages.currentIndex()==2:
            self.plot()
        elif self.engine and self.pages.currentIndex()==0:
            self.demo()

    def demo(self):
        if not self.engine:
            return
        m = self.mode.currentIndex()
        choices = self.engine.demos[m]
        c,p = choices[self.demo_index[m]%len(choices)]
        self.demo_index[m] += 7
        self.single(p,m,c)

    def single(self,p,m,c=None):
        if not self.engine:
            return
        self.mode.blockSignals(True)
        self.mode.setCurrentIndex(m)
        self.mode.blockSignals(False)
        self.result = None
        self.input.clear()
        self.pred.setText('—')
        self.file.setText(Path(p).name)
        self.truth.clear()
        self.details.setText('等待识别结果')
        for pic,label in self.neighbors:
            pic.clear()
            label.clear()
        self.go(0)
        self.run(lambda _:self.engine.predict([p],m)[0],lambda r:self.show_result(r,c))

    def show_result(self,r,c=None):
        self.result = r
        self.display(self.input,r['path'],340)
        self.file.setText(Path(r['path']).name)
        self.pred.setText(name(r['label']))
        a,b = r['distances']
        self.details.setText(f'到类别中心的平方距离（越小越近）\n合闸   {a:.4f}       分闸   {b:.4f}' if r['mode']
                             else f"最近邻匹配   /   余弦相似度   {r['near'][0][2]:.5f}")
        self.truth.setText(('样本标注   '+name(c)+'   ·   '+('一致' if c==r['label'] else '不一致')) if c else '外部图片   ·   无标注')
        for (pic,label),(cls,p,s) in zip(self.neighbors,r['near']):
            self.display(pic,p,135)
            label.setText(f'{name(cls)}  {s:.4f}')
        self.status.setText(f"当前模型   {self.engine.path.name}     /     参考图库   {len(self.engine.rows[r['mode']]):,} 张     /     可直接拖入单张或多张图片")

    def open_files(self,multi=False):
        paths,_ = QFileDialog.getOpenFileNames(self,'选择图片','','图片 (*.jpg *.png *.jpeg *.bmp *.webp)')
        self.accept_paths(paths,multi)

    def dragEnterEvent(self,event):
        if self.engine and not self.worker and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self,event):
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        self.accept_paths([p for p in paths if Path(p).suffix.lower() in EXT],self.pages.currentIndex()==1)
        event.acceptProposedAction()

    def accept_paths(self,paths,multi=False):
        if not paths or not self.engine:
            return
        m = self.mode.currentIndex()
        if len(paths)==1 and not multi:
            self.single(paths[0],m)
            return
        self.go(1)
        def process(report):
            results = []
            for i in range(0,len(paths),32):
                group = paths[i:i+32]
                try:
                    results.extend(self.engine.predict(group,m))
                except Exception:
                    for p in group:
                        try:
                            results.extend(self.engine.predict([p],m))
                        except Exception as exc:
                            results.append(dict(path=p,mode=m,error=str(exc),model=str(self.engine.path)))
                report(f'已处理 {len(results)} / {len(paths)}')
            return results
        self.run(process,self.populate)

    def batches(self):
        l = self.page()
        l.addLayout(row(button('选择多张图片',lambda:self.open_files(True),True),
                        button('选择文件夹',self.folder),button('清空',lambda:self.populate([])),
                        None,button('导出 CSV',self.export)))
        self.grid = table(['文件名','预测类别','最近图相似度','处理状态'])
        self.grid.cellDoubleClicked.connect(self.recheck)
        l.addWidget(self.grid)
        self.summary = text('拖入图片开始批量识别，双击结果可用当前模型复查。','sub')
        l.addWidget(self.summary)

    def folder(self):
        path = QFileDialog.getExistingDirectory(self,'选择文件夹')
        if path:
            files = [str(p) for p in Path(path).iterdir() if p.is_file() and p.suffix.lower() in EXT]
            if not files:
                self.status.setText('该目录下没有支持的图片')
            self.accept_paths(files,True)

    def populate(self,results):
        self.batch = results
        self.mode.setEnabled(not results)
        self.grid.setRowCount(len(results))
        for i,r in enumerate(results):
            for j,val in enumerate(self.fields(r)):
                cell = QTableWidgetItem(val)
                cell.setToolTip(r['path'] if not j else val)
                self.grid.setItem(i,j,cell)
        if results:
            self.mode.blockSignals(True)
            self.mode.setCurrentIndex(results[0]['mode'])
            self.mode.blockSignals(False)
        self.summary.setText(f"共 {len(results)} 张   /   失败 {sum('error' in r for r in results)} 张   ·   双击复查，清空后可更换任务类型。"+('   '+Path(results[0]['model']).name if results else ''))

    def recheck(self,i,j):
        r = self.batch[i]
        self.single(r['path'],r['mode'])

    def fields(self,r):
        return [Path(r['path']).name,name(r.get('label','—')),
                '—' if 'error' in r else f"{r['near'][0][2]:.6f}",r.get('error','成功')]

    def export(self):
        if not self.batch:
            self.status.setText('请先添加待识别图片')
            return
        path,_ = QFileDialog.getSaveFileName(self,'导出结果','results.csv','CSV (*.csv)')
        if path:
            try:
                with open(path,'w',encoding='utf-8-sig',newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['文件名','预测类别','最近图余弦相似度','状态','路径','模式','模型'])
                    for r in self.batch:
                        vals = self.fields(r)+[r['path'],MODES[r['mode']],r['model']]
                        w.writerow(["'"+s if s.startswith(('=','+','@','-')) and len(s)>1 else s for s in vals])
                self.status.setText('已保存   '+path)
            except OSError as exc:
                QMessageBox.warning(self,'无法保存',str(exc))

    def space(self):
        l = self.page()
        l.addWidget(text('参考图库  /  PCA 二维投影','head'))
        l.addWidget(text('每个点代表一张参考图。选择类别可突出对应样本，投影距离仅供观察。','sub'))
        self.filter = QComboBox()
        self.filter.currentIndexChanged.connect(self.draw)
        l.addWidget(self.filter)
        self.scene = QGraphicsScene(self)
        self.view = QGraphicsView(self.scene)
        self.view.setSceneRect(0,0,840,440)
        l.addWidget(self.view)

    def plot(self):
        if not self.engine:
            return
        self.filter.blockSignals(True)
        self.filter.clear()
        self.filter.addItem('全部类别',None)
        self.classes = sorted({c for c,p in self.engine.rows[self.mode.currentIndex()]})
        for i,c in enumerate(self.classes):
            swatch = QPixmap(16,16)
            swatch.fill(self.color(i))
            self.filter.addItem(QIcon(swatch),name(c),c)
        self.filter.blockSignals(False)
        self.draw()

    def color(self,i):
        return QColor.fromHsv((172+i*137)%360,175,181)

    def draw(self):
        self.scene.clear()
        self.status.setText(f"当前模型   {self.engine.path.name}    /    参考图库   {len(self.engine.rows[self.mode.currentIndex()]):,} 张")
        m = self.mode.currentIndex()
        group = self.filter.currentData()
        xy = self.engine.coords[m]
        xy = (xy-xy.min(0))/(xy.max(0)-xy.min(0)+1e-8)
        for (x,y),(c,p) in zip(xy,self.engine.rows[m]):
            focus = not group or group==c
            color = self.color(self.classes.index(c)) if focus else QColor('#dce4ea')
            dot = self.scene.addEllipse(16+800*float(x),16+400*float(y),7,7,
                                       QPen(Qt.NoPen),QBrush(color))
            dot.setZValue(int(focus))
            dot.setToolTip(name(c)+' · '+Path(p).name)
        QTimer.singleShot(0,self.fit_plot)

    def fit_plot(self):
        self.view.fitInView(self.view.sceneRect(),Qt.KeepAspectRatio)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,'view'):
            self.fit_plot()

    def mistakes(self):
        l = self.page()
        l.addWidget(text('最佳模型 · 刀闸历史误判','head'))
        log = RUN/'error_log_isolate_close_vs_isolate_open.txt'
        lines = log.read_text(encoding='utf8').splitlines() if log.exists() else []
        self.errors = [p for p in lines if Path(p).suffix.lower() in EXT and '/' in p]
        self.error_filter = QComboBox()
        self.error_filter.addItems(['全部误判','合闸 → 分闸','分闸 → 合闸'])
        self.error_filter.currentIndexChanged.connect(self.list_errors)
        self.error_count = text('','sub')
        l.addLayout(row(self.error_filter,self.error_count,None,
                        button('用当前模型复查',self.review,True)))
        area = row()
        l.addLayout(area,1)
        self.error_list = QListWidget()
        self.error_list.currentRowChanged.connect(self.preview)
        self.error_list.itemDoubleClicked.connect(lambda _:self.review())
        area.addWidget(self.error_list,3)
        box,layout = panel()
        self.error_image = photo(250)
        self.error_text = text('')
        layout.addWidget(self.error_image)
        layout.addWidget(self.error_text)
        area.addWidget(box,2)
        self.list_errors()

    def list_errors(self):
        n = self.error_filter.currentIndex()
        self.filtered = [(p,'isolate_close' if '/isolate-close/' in p else 'isolate_open')
                         for p in self.errors if not n or ('/isolate-close/' in p)==(n==1)]
        self.error_list.clear()
        self.error_list.addItems([Path(p).name for p,c in self.filtered])
        self.error_count.setText(f'{len(self.filtered)} 张')
        self.error_list.setCurrentRow(0)

    def preview(self,i):
        if self.engine and i>=0:
            p,c = self.filtered[i]
            self.display(self.error_image,p,280)
            self.error_text.setText('标注  '+name(c)+'    /    历史预测  '+('分闸' if c=='isolate_close' else '合闸'))

    def review(self):
        i = self.error_list.currentRow()
        if i>=0:
            p,c = self.filtered[i]
            self.single(p,1,c)

    def models(self):
        l = self.page()
        frame,box = panel()
        box.addWidget(text('当前模型','head'))
        self.current = text('尚未加载','sub')
        self.current.setWordWrap(True)
        box.addWidget(self.current)
        box.addLayout(row(button('加载最佳权重',lambda:self.load(BEST),True),
                          button('加载最后一轮',lambda:self.load(RUN/'model.pth')),
                          button('选择本地权重',self.choose),None))
        box.addWidget(text('支持本项目 ResNet18 的 128 维权重。切换模型后自动匹配对应的参考特征缓存。','sub'))
        l.addWidget(frame)
        l.addWidget(text('本地权重  /  双击加载','head'))
        self.weights = QListWidget()
        self.files = sorted((ROOT/'saved_models').rglob('*.pth'))
        self.weights.addItems([str(p.relative_to(ROOT)) for p in self.files])
        self.weights.itemDoubleClicked.connect(lambda _:self.load(self.files[self.weights.currentRow()]))
        l.addWidget(self.weights)
        l.addLayout(row(button('查看 50 轮训练报告',lambda:QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(RUN/'report.html')))),None))

    def choose(self):
        path,_ = QFileDialog.getOpenFileName(self,'选择可信的模型权重',str(ROOT),'PyTorch (*.pth *.pt)')
        if path:
            self.load(path)


if __name__=='__main__':
    app = QApplication(sys.argv)
    win = Studio()
    win.show()
    sys.exit(app.exec())

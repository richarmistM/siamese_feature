"""Run with python test_desktop.py after training full50."""
import os
from PySide6.QtCore import Qt
import tempfile
import time
from pathlib import Path
from unittest.mock import patch
from desktop import QApplication,Studio,ROOT,RUN,QFileDialog

def test_flow():
    app = QApplication.instance() or QApplication([])
    win = Studio()
    win.setAttribute(Qt.WA_DontShowOnScreen)
    win.show()

    def wait():
        deadline = time.monotonic()+150
        while True:
            app.processEvents()
            if not win.worker:
                break
            assert time.monotonic()<deadline
            time.sleep(.02)
        app.processEvents()

    wait()
    assert win.result and len(win.result['near'])==5
    print(win.result['label'],win.result['path'])
    win.grab().save(str(RUN/'desktop.png'))
    win.go(3)
    assert not win.error_image.pixmap().isNull()
    win.error_filter.setCurrentIndex(2)
    assert len(win.filtered)==290
    win.review()
    wait()
    assert win.result['label']=='isolate_close'
    win.grab().save(str(RUN/'review.png'))
    win.go(2)
    win.mode.setCurrentIndex(0)
    win.filter.setCurrentIndex(2)
    app.processEvents()
    assert len(win.scene.items())==1998
    win.grab().save(str(RUN/'space.png'))
    with tempfile.TemporaryDirectory() as folder:
        f=Path(folder)/'样本.jpg'
        f.write_bytes(win.engine.read(win.engine.demos[0][45][1]))
        win.accept_paths([str(f),str(f)+'x'])
        wait()
        assert len(win.batch)==2 and 'error' in win.batch[1]
        csv_path=f.with_suffix('.csv')
        with patch.object(QFileDialog,'getSaveFileName',return_value=(str(csv_path),'')):
            win.export()
        assert '样本.jpg' in csv_path.read_text(encoding='utf-8-sig')
        win.recheck(0,0)
        wait()
        assert win.result['mode']==0
    win.go(4)
    win.load(RUN/'model.pth')
    wait()
    assert win.engine.path==RUN/'model.pth'
    win.close()
    print('Desktop checks passed')

if __name__=='__main__':
    test_flow()

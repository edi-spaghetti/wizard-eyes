"""The VM's screen as JPEGs, for the planner's page (planner/screen.py,
RemoteScreens): run in the VM with the engine's venv, over SSH. Each line on
stdin asks for one picture: "<width> <quality>" (width 0: the screen's own
size); each answer is "<length>\n" then that many bytes of JPEG ("0\n": no
picture, the reason on stderr). Reads the X display (Xvfb :0), never touches
input."""
import io
import os
import sys

os.environ.setdefault('DISPLAY', ':0')


def main():
    import mss
    from PIL import Image
    out = sys.stdout.buffer
    fast = getattr(Image, 'Resampling', Image).BILINEAR
    with mss.mss() as sct:
        mon = sct.monitors[0]
        for line in sys.stdin:
            try:
                w, q = (int(x) for x in line.split()[:2])
                shot = sct.grab(mon)
                img = Image.frombytes('RGB', shot.size, shot.bgra, 'raw', 'BGRX')
                if w and img.width > w:
                    img = img.resize((w, round(img.height * w / img.width)),
                                     fast)
                buf = io.BytesIO()
                img.save(buf, 'JPEG', quality=max(10, min(95, q)))
                data = buf.getvalue()
            except Exception as e:      # (a picture missed, the next one asked)
                print(f'no picture: {e}', file=sys.stderr, flush=True)
                data = b''
            out.write(b'%d\n' % len(data))
            out.write(data)
            out.flush()


if __name__ == '__main__':
    main()

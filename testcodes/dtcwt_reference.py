"""Generate an independent dtcwt 0.14.0 oracle for the CUDA test executable.
Run in a test-only Python environment with dtcwt, numpy, scipy installed.
"""
from pathlib import Path
import numpy as np
# Compatibility for the reference library on NumPy 2; no production dependency.
np.int = int
np.issubsctype = np.issubdtype
np.asfarray = lambda a, dtype=np.float64: np.asarray(a, dtype=dtype)
import dtcwt
from dtcwt.numpy.transform2d import c2q

out = Path(__file__).resolve().parents[1] / 'build/dtcwt-reference/cases'
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(14593)
manifest = []
def save(path, a):
    np.asarray(a, dtype='<f4').tofile(out / path)

for bank, qshift in enumerate(['qshift_a', 'qshift_b']):
    for levels in range(1, 7):
        for w, h in [(64,64), (65,49), (1,17), (17,1), (3,2)]:
            case = len(manifest)
            normalized = (case % 2) == 1
            src = rng.normal(size=(h,w,2)).astype(np.float32)
            save(f'{case}-input.bin',src)
            radius = np.linalg.norm(src.astype(float),axis=-1)
            x = src / radius[...,None] if normalized else src.astype(float)
            multiple = 2**levels
            x = np.pad(x,((0,(-h)%multiple),(0,(-w)%multiple),(0,0)),mode='symmetric')
            t = dtcwt.Transform2d(biort='near_sym_a',qshift=qshift)
            pyramids = [t.forward(x[:,:,c],nlevels=levels) for c in range(2)]
            save(f'{case}-low.bin',np.stack([p.lowpass for p in pyramids],axis=-1))
            for j in range(levels):
                for band, orientations in enumerate([[2,3],[0,5],[1,4]]):
                    save(f'{case}-detail-{j}-{band}.bin',np.stack([
                        c2q(p.highpasses[j][:,:,orientations], np.ones(2)) for p in pyramids],axis=-1))
            # Joint C/S soft shrinkage in each complex directional subband.
            for j in range(levels):
                norm = np.sqrt(sum(np.abs(p.highpasses[j])**2 for p in pyramids))
                gain = np.maximum(0,1 - (2*1.5*(.5**j)*.03)/np.maximum(norm,1e-20))
                for p in pyramids:
                    p.highpasses[j][:] *= gain
            result = np.stack([t.inverse(p)[:h,:w] for p in pyramids],axis=-1)
            if normalized:
                result *= radius[...,None]
            save(f'{case}-filtered.bin',result)
            manifest.append(f'{case} {w} {h} {levels} {bank} {int(normalized)}')
(out/'manifest.txt').write_text('\n'.join(manifest)+'\n')
print(f'Generated {len(manifest)} independent reference cases in {out}')

"""One 42-step mechanical replay. The optional oracle runs after all outputs."""
import argparse
from pathlib import Path
import numpy as np

from engine import Plan, Capacity, config
from folds import coil
from shell import Shell


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('--check', action='store_true', help='audit all stored chords after the advance')
    cmd.add_argument('--output', type=Path, help='optional new .npz file')
    args = cmd.parse_args()

    rest, faces, x, v = coil()
    model = Shell(rest, faces, density=1., shear=40., bulk=40., bend=.0005)
    settings = config(h=.025, gap=.04, pitch=.18, kind='support', chart=True)
    frames = [x.copy()]
    energy = []
    loss = []
    with Plan(rest, model.mass, faces, capacity=Capacity(240000,36000,96000,48000)) as plan:
        for step in range(1, 43):
            x, v, record = plan.run(x, v, settings, material=True)
            if record.responses:
                print(f'Step {step:2d}   pressure coordinates {record.responses:4d}'
                      f'   peak velocity change {record.amplitude:.6f}')
            if step == 1:
                energy.append(record.initial)
            energy.append(record.final)
            loss.append(record.loss)
            frames.append(x.copy())

    poses = np.asarray(frames)
    print(f'Initial energy {energy[0]:.7f}   final energy {energy[-1]:.7f}'
          f'   total impulse loss {sum(loss):.7f}')
    if args.output is not None:
        with args.output.open('xb') as stream:
            np.savez_compressed(stream, x=poses, t=faces, h=settings.step, energy=energy, loss=loss)
    if args.check:
        from checks.interval import audit
        from checks.clipped import test
        proof = audit(poses, faces)
        local = sum(test(a,b,faces)['ok'] for a,b in zip(poses,poses[1:]))
        print(f'Field proof covered {local}/42 chords. Independent oracle left'
              f' {proof["unknown"]} of {proof["tests"]} support tests undecided.')


if __name__ == '__main__':
    main()

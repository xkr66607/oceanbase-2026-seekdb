"""Prepare an isolated AMD validation tree; never changes the installed hipVS.

Run from a full Git checkout inside the official seekdb-hipvs image. The SIFT
folder must contain sift-base.npy, sift-query.npy and exact sift-gt.npy.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--sift-data', type=Path, required=True)
    args = parser.parse_args()
    repo, root, data = args.repo.resolve(), args.root.resolve(), args.sift_data.resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError('Choose an empty validation directory: '+str(root))
    sources = repo/'tools/hipvs_bridge'
    for filename in ('sift-base.npy','sift-query.npy','sift-gt.npy'):
        if not (data/filename).is_file():
            raise FileNotFoundError(data/filename)
    root.mkdir(parents=True, exist_ok=True)
    (root/'source').symlink_to(repo, target_is_directory=True)
    (root/'data').mkdir()
    for filename in ('sift-base.npy','sift-query.npy','sift-gt.npy'):
        (root/'data'/filename).symlink_to(data/filename)
    for filename in ('build.sh','seekdb_cuvs_bridge.h','test_workspace.cpp','test_persistence.cpp',
                     'bench_bridge.py','sql_lifecycle.py','sql_end_to_end.py','monitor_gpu.py',
                     'validate_amd_wide64.py'):
        shutil.copyfile(sources/filename, root/filename)
    variants = [('frozen','634888d9b037153fa143d2c913ba4b25503e1d62'),
                ('parent','58ec6a560f66c649cd3ba0b20c97e969d33cb393'),('worker64final',None)]
    for name, revision in variants:
        folder = root/name
        folder.mkdir()
        for filename in ('build.sh','seekdb_cuvs_bridge.h','test_workspace.cpp','test_persistence.cpp'):
            shutil.copyfile(sources/filename, folder/filename)
        if revision:
            code = subprocess.check_output(['git','show',revision+':tools/hipvs_bridge/seekdb_cuvs_bridge.c'],cwd=repo)
            (folder/'seekdb_cuvs_bridge.c').write_bytes(code)
        else:
            shutil.copyfile(sources/'seekdb_cuvs_bridge.c', folder/'seekdb_cuvs_bridge.c')
        subprocess.run(['bash',str(folder/'build.sh'),str(folder/'libseekdb_cuvs_bridge.so')],
                       env=os.environ.copy(),check=True)
    print('AMD validation tree prepared:',root)
    print('Compile seekdb with the official command before running validate_amd_wide64.py.')


if __name__ == '__main__':
    main()

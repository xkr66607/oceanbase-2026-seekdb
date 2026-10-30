#!/usr/bin/env python3
"""Link the AI Google Tests against the same CMake database object graph."""
import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--deps', type=Path, required=True)
    parser.add_argument('--cmake', default='cmake')
    args = parser.parse_args()
    subprocess.run([args.cmake, '--build', str(args.build), '--target', 'oceanbase', '-j4'], check=True)
    entries = json.loads((args.build / 'compile_commands.json').read_text())
    entry = next(item for item in entries if 'unity_ob_sql_ob_sql_engine_expr_1_c__' in item['file'])
    command = entry.get('arguments') or shlex.split(entry['command'])
    flags = []
    index = 0
    while index < len(command):
        token = command[index]
        if token in ('-c', '-o', '-MT', '-MF', '-MQ'):
            index += 2
        elif token in ('-MD', '-MMD'):
            index += 1
        else:
            flags.append(token)
            index += 1
    out = args.build / 'ai-function-unit'
    out.mkdir(exist_ok=True)
    sources = ['test_ob_openai_utils.cpp', 'ob_expr_ai_prompt_test.cpp', 'ai_function_test_main.cpp']
    objects = []
    for name in sources:
        obj = out / (name + '.o')
        subprocess.run(flags + ['-c', str(Path(__file__).with_name(name)), '-o', str(obj)],
                       cwd=entry['directory'], check=True)
        objects.append(str(obj))
    library = args.build / 'src/observer/liboceanbase.so'
    binary = out / 'test_ai_functions'
    subprocess.run([flags[0], '-fuse-ld=lld',
        '--gcc-toolchain=' + str(args.deps / 'usr/local/oceanbase/devtools'),
        '-static-libstdc++', '-static-libgcc', '-o', str(binary)] + objects + [str(library),
        str(args.deps / 'usr/local/oceanbase/deps/devel/lib/libgtest.a'), '-pthread', '-ldl',
        '-Wl,-rpath,' + str(library.parent), '-Wl,--gc-sections'], check=True)
    with (out / 'results.log').open('w') as log:
        result = subprocess.run([str(binary), '--gtest_output=xml:' + str(out / 'results.xml')],
            stdout=log, stderr=subprocess.STDOUT, cwd=out)
    print((out / 'results.log').read_text()[-12000:])
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()

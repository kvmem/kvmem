"""Compile and run the prepared NInfer host policy contracts with no CUDA dependency."""
import argparse
import json
import os
from pathlib import Path
import shutil
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1] / 'backends/ninfer')
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--plan-only', action='store_true', help='inspect the focused Ninja plan without building')
    args = parser.parse_args()
    source, build = args.source.resolve(), args.build.resolve()
    shared_core = Path(__file__).resolve().parents[1] / 'kvmem'
    shared_include = shared_core / 'include'
    compiler = shutil.which('cl' if os.name == 'nt' else 'c++')
    if not compiler:
        parser.error('a C++ compiler environment is required')
    ninja = shutil.which('ninja')
    if not ninja and os.name == 'nt':
        vswhere = Path(os.environ['ProgramFiles(x86)']) / 'Microsoft Visual Studio/Installer/vswhere.exe'
        installation = subprocess.check_output([str(vswhere), '-latest', '-products', '*',
            '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64', '-property',
            'installationPath'], text=True).strip()
        ninja = str(Path(installation) / 'Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe')
    if not ninja:
        parser.error('Ninja is required for the focused build audit')
    test = source / 'tests/models/qwen3_5/test_dflash_conditioning.cpp'
    window_test = source / 'tests/models/qwen3_5/test_kvmem_window_policy.cpp'
    targets = ['ninfer_dflash_conditioning_host', 'ninfer_window_policy_host']
    if not test.is_file() or not window_test.is_file():
        parser.error('prepare the pinned NInfer source before running this test')
    project = build / 'project'
    project.mkdir(parents=True, exist_ok=True)
    (project / 'CMakeLists.txt').write_text(
        'cmake_minimum_required(VERSION 3.24)\nproject(ninfer_policy LANGUAGES CXX)\n'
        'find_package(Threads REQUIRED)\n'
        'add_subdirectory("' + shared_core.as_posix() + '" kvmem-core EXCLUDE_FROM_ALL)\n'
        'add_executable(ninfer_dflash_conditioning_host "' + test.as_posix() + '" "' +
        (source / 'src/runtime/engine/public_types.cpp').as_posix() + '")\n'
        'target_link_libraries(ninfer_dflash_conditioning_host PRIVATE kvmem Threads::Threads)\n'
        'target_compile_features(ninfer_dflash_conditioning_host PRIVATE cxx_std_20)\n'
        'target_include_directories(ninfer_dflash_conditioning_host PRIVATE "' +
        (source / 'include').as_posix() + '" "' + (source / 'src').as_posix() + '" "' + shared_include.as_posix() + '")\n'
        'add_executable(ninfer_window_policy_host "' + window_test.as_posix() + '")\n'
        'target_compile_features(ninfer_window_policy_host PRIVATE cxx_std_20)\n'
        'target_include_directories(ninfer_window_policy_host PRIVATE "' +
        (source / 'src').as_posix() + '" "' + shared_include.as_posix() + '")\n',
        encoding='utf-8')
    subprocess.run(['cmake', '-S', str(project), '-B', str(build), '-G', 'Ninja',
                    '-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_TRY_COMPILE_CONFIGURATION=Release',
                    '-DCMAKE_MAKE_PROGRAM=' + ninja,
                    '-DCMAKE_CXX_COMPILER=' + compiler], check=True)
    if os.name == 'nt':
        # Some localized CMake installations misdecode cl's /showIncludes prefix. Derive the
        # actual bytes before building; correct the rule, never fabricate dependency records.
        command = [compiler, '/nologo', '/std:c++20', '/EHsc', '/Zs', '/showIncludes',
                   '/I' + str(source / 'include'), '/I' + str(source / 'src'), '/I' + str(shared_include), str(test)]
        probe = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
        line = next(line for line in probe.stdout.splitlines() if b'dflash_conditioning.h' in line)
        path = re.search(rb'[A-Za-z]:[/\\]', line)
        if path is None:
            raise RuntimeError('MSVC include-prefix probe did not report an absolute header path')
        prefix = line[:path.start()].rstrip() + b' '
        rules = build / 'CMakeFiles/rules.ninja'
        original = rules.read_bytes()
        corrected, count = re.subn(rb'(?m)^msvc_deps_prefix = [^\r\n]*',
                                  lambda _: b'msvc_deps_prefix = ' + prefix, original)
        if count != 1:
            raise RuntimeError('expected one generated MSVC dependency-prefix rule')
        if corrected != original:
            rules.write_bytes(corrected)
        (build / 'msvc-prefix-probe.json').write_text(json.dumps(
            {'command': command, 'actual_prefix_hex': prefix.hex(),
             'corrected_generated_rule': corrected != original}, indent=2), encoding='utf-8')
    plan = subprocess.check_output([ninja, '-C', str(build), '-n', '-d', 'explain',
                                   *targets], stderr=subprocess.STDOUT, text=True)
    (build / 'policy-plan.log').write_text(plan, encoding='utf-8')
    print(plan)
    compilations = [line.replace('\\', '/') for line in plan.splitlines() if 'Building ' in line]
    # Bound each policy target and the portable host build. Account for the indexer and
    # the three portable capture sources individually, even on partial builds.
    remaining = {'/ninfer_dflash_conditioning_host.dir/': 2, '/ninfer_window_policy_host.dir/': 1,
                 '/kvmem.dir/src/host/': 26}
    capture = {f'/kvmem.dir/third_party/kvmem-vllm/src/{name}.cpp'
               for name in ('kvmem_repository', 'kvmem_repository_gc', 'kvmem_gc')}
    indexer = '/kvmem.dir/src/host/qsa_indexer.cpp'
    indexer_seen = False
    for line in compilations:
        if 'Building CXX object ' in line:
            if line.endswith((indexer + '.o', indexer + '.obj')):
                if indexer_seen:
                    raise RuntimeError('duplicate QSA indexer in policy plan')
                indexer_seen = True
                continue
            target = next((key for key in remaining if key in line), None)
            if target and remaining[target]:
                remaining[target] -= 1
                continue
            source = next((key for key in capture if line.endswith((key + '.o', key + '.obj'))), None)
            if source:
                capture.remove(source)
                continue
        raise RuntimeError('policy test expanded beyond the host test and portable KVMem library')
    if args.plan_only:
        return
    subprocess.run([ninja, '-C', str(build), '-j', '8', *targets], check=True)
    for target in targets:
        executable = build / (target + '.exe' if os.name == 'nt' else target)
        subprocess.run([str(executable)], check=True)


if __name__ == '__main__':
    main()

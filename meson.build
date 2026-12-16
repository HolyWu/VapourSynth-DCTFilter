project('DCTFilter', 'cpp',
    default_options: ['buildtype=release', 'b_lto=true', 'b_ndebug=if-release', 'cpp_std=c++20'],
    license: 'MIT',
    license_files: 'LICENSE',
    meson_version: '>=1.6.0',
    version: '3.2',
)

py = import('python').find_installation(pure: false)

version = meson.project_version().split('.')

add_project_arguments(
    '-DDCTFILTER_VERSION_MAJOR=@0@'.format(version[0].to_int()),
    '-DDCTFILTER_VERSION_MINOR=@0@'.format(version.get(1, '0').to_int()),
    '-ffp-contract=fast',
    '-fno-math-errno',
    '-fno-trapping-math',
    '-I' + run_command(py, '-c', 'import vapoursynth as vs; print(vs.get_include())', check: true).stdout().strip(),
    language: 'cpp',
)

shared_module('dctfilter',
    files('src/dctfilter.cpp'),
    dependencies: dependency('fftw3f'),
    gnu_symbol_visibility: 'hidden',
    install: true,
    install_dir: py.get_install_dir() / 'vapoursynth/plugins',
    name_prefix: '',
)

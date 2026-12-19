project('DCTFilter', 'cpp',
    default_options: ['buildtype=release', 'b_lto=true', 'b_ndebug=if-release', 'cpp_std=c++20'],
    license: 'MIT',
    license_files: 'LICENSE',
    meson_version: '>=1.6.0',
    version: '3.2',
)

py = import('python').find_installation(pure: false)

version = meson.project_version().split('.')

vulkan_dep = dependency('vulkan', required: false, version: '>=1.4.304')
if not (
    vulkan_dep.found() and
    meson.get_compiler('cpp').has_header_symbol('vulkan/vulkan_core.h', 'VK_API_VERSION_1_4', dependencies: vulkan_dep)
)
    vulkan_dep = subproject('vulkan-headers').get_variable('vulkan_headers_dep')
endif

add_project_arguments(
    '-DDCTFILTER_VERSION_MAJOR=@0@'.format(version[0].to_int()),
    '-DDCTFILTER_VERSION_MINOR=@0@'.format(version.get(1, '0').to_int()),
    '-DVS_USE_API_43',
    '-ffp-contract=fast',
    '-fno-math-errno',
    '-fno-trapping-math',
    '-I' + run_command(py, '-c', 'import vapoursynth as vs; print(vs.get_include())', check: true).stdout().strip(),
    language: 'cpp',
)

shared_module('dctfilter',
    files('src/dctfilter.cpp', 'src/dctfilter_vulkan.cpp'),
    dependencies: vulkan_dep.partial_dependency(compile_args: true, includes: true),
    gnu_symbol_visibility: 'hidden',
    install: true,
    install_dir: py.get_install_dir() / 'vapoursynth/plugins',
    name_prefix: '',
)

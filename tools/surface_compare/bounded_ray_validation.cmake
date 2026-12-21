# Run from the sparse-conv-gpis-tungsten root in PowerShell.
# Reuse the Bounded-GPIS build directory configured with its dependencies.
# cmake -S bounded-gpis -B build/bounded-gpis-release "-DCMAKE_PROJECT_Tungsten_INCLUDE=$((Get-Location).Path)/tools/surface_compare/bounded_ray_validation.cmake"
# cmake --build build/bounded-gpis-release --config Release --target bounded_ray_validation --parallel 4
# build/bounded-gpis-release/Release/bounded_ray_validation.exe scene.json rays.json output.csv
#
# Defer until the Bounded-GPIS project has configured core_libs. This leaves
# both rendering projects' CMakeLists.txt and default build targets untouched.
function(add_bounded_ray_validation)
    add_executable(bounded_ray_validation EXCLUDE_FROM_ALL
        "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/bounded_ray_validation.cpp")
    target_link_libraries(bounded_ray_validation PRIVATE ${core_libs})
endfunction()
cmake_language(DEFER CALL add_bounded_ray_validation)

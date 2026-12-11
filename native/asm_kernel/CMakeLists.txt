cmake_minimum_required(VERSION 3.24)
project(asm_kernel VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# LGPL-2.1 Compliance: OpenCASCADE & OndselSolver MUST be linked dynamically (.dll / .so)
option(ASM_KERNEL_WITH_OCCT "Enable OpenCASCADE 7.9 B-Rep kernel integration" ON)
option(ASM_KERNEL_WITH_EIGEN "Enable Eigen3 QR/SVD virtual constraint reduction (M2)" ON)
option(ASM_KERNEL_WITH_ONDSEL "Enable in-memory OndselSolver kinematics (M2, LGPL-2.1 DLL)" OFF)
option(ASM_KERNEL_WITH_COAL "Enable Coal (HPP-FCL) BVH broadphase & CCD (M2, BSD)" OFF)
option(ASM_KERNEL_WITH_CHRONO "Enable Project Chrono + Chrono::Cascade L4-A dynamics (M3, BSD-3)" OFF)

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)

set(ASM_KERNEL_SOURCES
    src/shm_writer.cpp
    src/brep_kernel.cpp
    src/l2_svd_reducer.cpp
    src/l3_coal_checker.cpp
    src/l4a_chrono_dynamics.cpp
    src/bindings.cpp
)

nanobind_add_module(asm_kernel STABLE_ABI ${ASM_KERNEL_SOURCES})

target_include_directories(asm_kernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(ASM_KERNEL_WITH_OCCT)
    find_package(OpenCASCADE REQUIRED)
    target_compile_definitions(asm_kernel PRIVATE ASM_KERNEL_HAS_OCCT=1)
    target_include_directories(asm_kernel PRIVATE ${OpenCASCADE_INCLUDE_DIR})
    target_link_libraries(asm_kernel PRIVATE
        TKernel
        TKMath
        TKG2d
        TKG3d
        TKGeomBase
        TKBRep
        TKGeomAlgo
        TKTopAlgo
        TKPrim
        TKBO
        TKFillet
        TKMesh
        TKShHealing
        TKXSBase
        TKDESTEP
    )
endif()

if(ASM_KERNEL_WITH_EIGEN)
    find_package(Eigen3 REQUIRED NO_MODULE)
    target_compile_definitions(asm_kernel PRIVATE ASM_KERNEL_HAS_EIGEN=1)
    target_link_libraries(asm_kernel PRIVATE Eigen3::Eigen)
endif()

if(ASM_KERNEL_WITH_ONDSEL)
    find_package(OndselSolver REQUIRED)
    target_compile_definitions(asm_kernel PRIVATE ASM_KERNEL_HAS_ONDSEL=1)
    target_link_libraries(asm_kernel PRIVATE OndselSolver::OndselSolver)
endif()

if(ASM_KERNEL_WITH_COAL)
    find_package(coal REQUIRED)
    target_compile_definitions(asm_kernel PRIVATE ASM_KERNEL_HAS_COAL=1)
    target_link_libraries(asm_kernel PRIVATE coal::coal)
endif()

if(ASM_KERNEL_WITH_CHRONO)
    find_package(Chrono CONFIG REQUIRED COMPONENTS Cascade)
    target_compile_definitions(asm_kernel PRIVATE ASM_KERNEL_HAS_CHRONO=1)
    target_link_libraries(asm_kernel PRIVATE ${CHRONO_LIBRARIES})
endif()

if(MSVC)
    target_compile_definitions(asm_kernel PRIVATE NOMINMAX)
    target_compile_options(asm_kernel PRIVATE /W4 /O2 /EHsc /bigobj)
else()
    target_compile_options(asm_kernel PRIVATE -Wall -Wextra -O3)
endif()

install(TARGETS asm_kernel LIBRARY DESTINATION packages/engine/src)

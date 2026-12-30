add_executable(armor27_classifier_test classifier_test.cpp)
target_link_libraries(armor27_classifier_test PRIVATE armor27::classifier opencv_imgcodecs)
add_test(NAME classifier COMMAND armor27_classifier_test "${PROJECT_SOURCE_DIR}/examples/red-1.png")
if(ARMOR27_BUILD_TOOLS)
  add_test(NAME classify_crop COMMAND armor27_classify "${PROJECT_SOURCE_DIR}/examples/red-1-crop.png")
  add_test(NAME classify_corners COMMAND armor27_classify "${PROJECT_SOURCE_DIR}/examples/red-1.png"
           258 309 315 311 314 362 257 360)
  set_tests_properties(classify_crop classify_corners PROPERTIES PASS_REGULAR_EXPRESSION "red one number=1")
endif()
if(ARMOR27_CLASSIFIER_ONLY)
  return()
endif()

add_executable(armor27_classifier_replay classifier_replay.cpp)
target_link_libraries(armor27_classifier_replay PRIVATE armor27 opencv_videoio)
add_test(NAME classifier_replay COMMAND armor27_classifier_replay "${PROJECT_SOURCE_DIR}/examples/red-3.mp4")

add_executable(armor27_test detector_test.cpp)
target_link_libraries(armor27_test PRIVATE armor27 opencv_imgcodecs)
add_test(NAME detector COMMAND armor27_test "${PROJECT_SOURCE_DIR}/examples/red-1.png")

find_package(OpenCV 4 REQUIRED COMPONENTS calib3d)
add_executable(armor27_corners corners_test.cpp)
target_link_libraries(armor27_corners PRIVATE armor27 opencv_calib3d)
add_test(NAME corners_and_pnp COMMAND armor27_corners)

add_executable(armor27_stress stress.cpp)
target_link_libraries(armor27_stress PRIVATE armor27 opencv_imgcodecs)

if(ARMOR27_BUILD_TOOLS)
  add_executable(armor27_check check_replay.cpp)
  target_link_libraries(armor27_check PRIVATE opencv_core opencv_videoio)
  target_compile_features(armor27_check PRIVATE cxx_std_17)

  function(armor27_replay name sample ext color)
    set(actual "${CMAKE_CURRENT_BINARY_DIR}/${name}.jsonl")
    set(reference "${PROJECT_SOURCE_DIR}/results/${sample}.jsonl")
    add_test(NAME ${name}_run COMMAND armor27_cli "${PROJECT_SOURCE_DIR}/examples/${sample}.${ext}"
             --color ${color} -o "${actual}")
    add_test(NAME ${name}_check COMMAND armor27_check "${reference}" "${actual}")
    set_tests_properties(${name}_run PROPERTIES FIXTURES_SETUP ${name})
    set_tests_properties(${name}_check PROPERTIES FIXTURES_REQUIRED ${name})
  endfunction()
  armor27_replay(photo red-1 png both)
  armor27_replay(video red-3 mp4 both)
  add_test(NAME video_default COMMAND "${CMAKE_COMMAND}"
           "-DCLI=$<TARGET_FILE:armor27_cli>" "-DCHECK=$<TARGET_FILE:armor27_check>"
           "-DSAMPLE=${PROJECT_SOURCE_DIR}/examples/red-3.mp4"
           "-DREFERENCE=${PROJECT_SOURCE_DIR}/results/red-3.jsonl"
           -P "${CMAKE_CURRENT_SOURCE_DIR}/video_cli.cmake")
  armor27_replay(red_only red-3 mp4 red)

  set(photo "${PROJECT_SOURCE_DIR}/examples/red-1.png")
  configure_file("${photo}" "${CMAKE_CURRENT_BINARY_DIR}/input.png" COPYONLY)
  add_test(NAME protect_input COMMAND armor27_cli input.png --preview input.png)
  add_test(NAME invalid_color COMMAND armor27_cli "${photo}" --color green)
  add_test(NAME invalid_size COMMAND armor27_cli "${photo}" --benchmark --bayer 0 10)
  set_tests_properties(protect_input invalid_color invalid_size PROPERTIES WILL_FAIL TRUE)
  add_test(NAME input_unchanged COMMAND "${CMAKE_COMMAND}" -E compare_files input.png "${photo}")
  set_tests_properties(input_unchanged PROPERTIES DEPENDS protect_input)
  add_test(NAME preview COMMAND armor27_cli "${photo}" --color red --preview outputs/one.png)
endif()

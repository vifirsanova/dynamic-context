add_executable(kv-ablation main.cpp)
target_compile_features(kv-ablation PRIVATE cxx_std_17)
target_include_directories(kv-ablation PRIVATE ${PROJECT_SOURCE_DIR}/contextlab_cpp/third_party)
target_link_libraries(kv-ablation PRIVATE llama)
add_executable(kv-ablation-tests tests.cpp)
target_compile_features(kv-ablation-tests PRIVATE cxx_std_17)
# assertions must remain active even in Release builds
if (MSVC)
  target_compile_options(kv-ablation-tests PRIVATE /UNDEBUG)
else()
  target_compile_options(kv-ablation-tests PRIVATE -UNDEBUG)
endif()
add_test(NAME kv-ablation-policy COMMAND kv-ablation-tests)

set(KV_ABLATION_TEST_MODEL "" CACHE FILEPATH "Optional local GGUF model for integration tests")
if(KV_ABLATION_TEST_MODEL)
  add_test(NAME kv-ablation-integration
    COMMAND ${CMAKE_COMMAND} "-DRUNNER=$<TARGET_FILE:kv-ablation>"
            "-DMODEL=${KV_ABLATION_TEST_MODEL}"
            "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/integration"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/integration.cmake)
endif()

# The batch runner currently requires Linux /proc and OpenSSL for fingerprints.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  add_executable(kv-study study.cpp)
  add_executable(kv-campaign campaign.cpp)
  add_executable(kv-pg19-prepare pg19_prepare.cpp)
  target_compile_features(kv-campaign PRIVATE cxx_std_17)
  target_include_directories(kv-campaign PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
  target_compile_features(kv-pg19-prepare PRIVATE cxx_std_17)
  target_include_directories(kv-pg19-prepare PRIVATE ${PROJECT_SOURCE_DIR}/contextlab_cpp/third_party)
  target_link_libraries(kv-pg19-prepare PRIVATE llama OpenSSL::Crypto)
  target_compile_features(kv-study PRIVATE cxx_std_17)
  target_include_directories(kv-study PRIVATE ${PROJECT_SOURCE_DIR}/contextlab_cpp/third_party ${CMAKE_CURRENT_SOURCE_DIR}/third_party)
  target_link_libraries(kv-study PRIVATE OpenSSL::Crypto)
  add_test(NAME kv-study-analysis COMMAND $<TARGET_FILE:kv-study> --self-test-analysis)
  if(KV_ABLATION_TEST_MODEL)
    add_test(NAME kv-campaign-integration
      COMMAND ${CMAKE_COMMAND} "-DCAMPAIGN=$<TARGET_FILE:kv-campaign>" "-DSTUDY=$<TARGET_FILE:kv-study>" "-DRUNNER=$<TARGET_FILE:kv-ablation>"
              "-DMODEL=${KV_ABLATION_TEST_MODEL}" "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}"
              "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/campaign-integration"
              -P ${CMAKE_CURRENT_SOURCE_DIR}/campaign-integration.cmake)
    add_test(NAME kv-study-integration
      COMMAND ${CMAKE_COMMAND} "-DSTUDY=$<TARGET_FILE:kv-study>" "-DRUNNER=$<TARGET_FILE:kv-ablation>"
              "-DMODEL=${KV_ABLATION_TEST_MODEL}" "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}"
              "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/study-integration"
              -P ${CMAKE_CURRENT_SOURCE_DIR}/study-integration.cmake)
  endif()
endif()

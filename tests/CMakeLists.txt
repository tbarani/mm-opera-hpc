add_executable(anderson-acceleration-test AndersonAccelerationTest.cxx)
target_link_libraries(anderson-acceleration-test PRIVATE MMOPERAHPC)

add_dependencies(check anderson-acceleration-test)
add_test(NAME AndersonAccelerationTest COMMAND anderson-acceleration-test)

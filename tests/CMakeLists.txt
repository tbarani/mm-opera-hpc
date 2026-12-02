add_executable(anderson-acceleration-test AndersonAccelerationTest.cxx)
target_link_libraries(anderson-acceleration-test PRIVATE MMOPERAHPC)

add_executable(loading-history-test LoadingHistoryTest.cxx)
target_link_libraries(loading-history-test PRIVATE MMOPERAHPC ${TFELTests})

add_dependencies(check anderson-acceleration-test loading-history-test)
add_test(NAME AndersonAccelerationTest COMMAND anderson-acceleration-test)
add_test(NAME LoadingHistoryTest COMMAND loading-history-test)

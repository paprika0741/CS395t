# Multi-file home-wifi scenario (one AP, churning clients, co-channel neighbors).
# Nested .cc files require this CMakeLists (ns-3's default scratch GLOB only
# sees top-level sources).

set(home_wifi_sources
  home-wifi.cc
  home-config.cc
  home-channel.cc
  home-traffic.cc
  home-client.cc
  home-interference.cc
  ap-observer.cc
  common/json.cc
)

get_scratch_prefix(home_wifi_prefix)

build_exec(
  EXECNAME home-wifi
  EXECNAME_PREFIX ${home_wifi_prefix}
  SOURCE_FILES ${home_wifi_sources}
  LIBRARIES_TO_LINK
    ${libcore}
    ${libnetwork}
    ${libinternet}
    ${libapplications}
    ${libmobility}
    ${libpropagation}
    ${libspectrum}
    ${libwifi}
    ${libpoint-to-point}
    ${libflow-monitor}
    ${libtraffic-control}
  EXECUTABLE_DIRECTORY_PATH ${CMAKE_OUTPUT_DIRECTORY}/scratch/home-wifi
)

# Includes use paths from the scenario root, e.g. "home-config.h" and
# "common/json.h".
target_include_directories(
  ${home_wifi_prefix}home-wifi
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
)

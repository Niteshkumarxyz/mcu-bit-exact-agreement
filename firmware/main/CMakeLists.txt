idf_component_register(SRCS "main.cc" "link.cc" "nk_core.cc"
  INCLUDE_DIRS "."
  PRIV_REQUIRES esp-tflite-micro esp-nn esp_wifi esp_netif esp_event nvs_flash esp_timer esp_partition esp_driver_uart esp_driver_gpio esp_driver_i2c esp_app_format mbedtls spi_flash esp_rom)
target_compile_options(${COMPONENT_LIB} PRIVATE -O2 -Wno-unused-parameter -Wno-missing-field-initializers)
target_compile_definitions(${COMPONENT_LIB} PRIVATE NK_VARIANT="${NK_VARIANT_NAME}" ${NK_DEFS})
# The component manager is off, so the kernel library is linked here by hand.
idf_component_get_property(tflm_lib esp-tflite-micro COMPONENT_LIB)
idf_component_get_property(nn_lib esp-nn COMPONENT_LIB)
target_link_libraries(${tflm_lib} PRIVATE ${nn_lib})
if(NK_SINGLE_ROUNDING)
  target_compile_definitions(${tflm_lib} PRIVATE TFLITE_SINGLE_ROUNDING=1)
endif()

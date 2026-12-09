# Firmware only: the training programs live in ../../bnn-experiments and are built on a PC.
idf_component_register(SRCS "main.cpp"
                    INCLUDE_DIRS "."
                    REQUIRES binnet esp_timer heap)

# The trained model to compile into the firmware (see embedded_model.hpp).
set(MODEL_FILE "${CMAKE_CURRENT_LIST_DIR}/../../bnn-experiments/models/mnist_1024x2_therm3_200ep.bnn")
get_filename_component(MODEL_FILE "${MODEL_FILE}" ABSOLUTE)
if(NOT EXISTS "${MODEL_FILE}")
    message(FATAL_ERROR "Model file not found: ${MODEL_FILE}")
endif()

target_compile_definitions(${COMPONENT_LIB} PRIVATE "MODEL_FILE=\"${MODEL_FILE}\"")

# Rebuild main.cpp when the model file changes.
set_property(SOURCE main.cpp APPEND PROPERTY OBJECT_DEPENDS "${MODEL_FILE}")

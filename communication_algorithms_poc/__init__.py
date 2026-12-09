def register():
    from vllm.platforms.cuda import CudaPlatform
    CudaPlatform.get_device_communicator_cls = lambda cls: "communication_algorithms_poc.custom_communicator.CustomCommunicator"
    print("Plugin loaded successfully")
    return "communication_algorithms_poc.custom_communicator.CustomCommunicator"
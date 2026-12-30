import ctypes as C


class Info(C.Structure):
    _fields_ = [
        ("sType", C.c_int),
        ("pNext", C.c_void_p),
        ("flags", C.c_uint),
        ("app", C.c_void_p),
        ("count_layers", C.c_uint),
        ("layers", C.c_void_p),
        ("count_ext", C.c_uint),
        ("ext", C.c_void_p),
    ]


v = C.CDLL("libvulkan.so.1")
v.vkCreateInstance.argtypes = [C.POINTER(Info), C.c_void_p, C.POINTER(C.c_void_p)]
v.vkEnumeratePhysicalDevices.argtypes = [
    C.c_void_p,
    C.POINTER(C.c_uint),
    C.POINTER(C.c_void_p),
]
v.vkGetPhysicalDeviceProperties.argtypes = [C.c_void_p, C.c_void_p]
v.vkGetPhysicalDeviceProperties.restype = None
v.vkDestroyInstance.argtypes = [C.c_void_p, C.c_void_p]
v.vkDestroyInstance.restype = None
h = C.c_void_p()
res = v.vkCreateInstance(C.byref(Info(1)), None, C.byref(h))
print("vkCreateInstance", res)
if res == 0:
    n = C.c_uint()
    res = v.vkEnumeratePhysicalDevices(h, C.byref(n), None)
    print("vkEnumeratePhysicalDevices", res, n.value)
    ds = (C.c_void_p * n.value)()
    if res == 0 and n.value:
        status = v.vkEnumeratePhysicalDevices(h, C.byref(n), ds)
        if status != 0:
            raise RuntimeError(f"vkEnumeratePhysicalDevices: {status}")
    for dev in ds:
        b = C.create_string_buffer(8192)
        v.vkGetPhysicalDeviceProperties(C.c_void_p(dev), C.byref(b))
        print(b.raw[20:276].split(b"\0", 1)[0].decode())

    v.vkDestroyInstance(h, None)

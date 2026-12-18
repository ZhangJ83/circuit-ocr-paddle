"""Optional brief cooling breaks during long Windows laptop evaluations. No changes to clocks or drivers."""
import os,time,sys,atexit
class ThermalPause:
    def __init__(self):
        self.handle=None
        self.blocked=0.
        if sys.platform!='win32' or os.environ.get('CIRCUITREAD_LAPTOP_GUARD','1')!='1':return
        try:
            import pynvml as nv
            nv.nvmlInit();self.api=nv;self.handle=nv.nvmlDeviceGetHandleByIndex(0)
            atexit.register(nv.nvmlShutdown)
        except Exception:self.handle=None
    def __call__(self):
        if self.handle is None:return
        try:
            temp=lambda:self.api.nvmlDeviceGetTemperature(self.handle,self.api.NVML_TEMPERATURE_GPU)
            if temp()<86:return
            start=time.monotonic()
            while temp()>84 and time.monotonic()-start<4.0:
                time.sleep(.28)
            self.blocked+=time.monotonic()-start
        except Exception:self.handle=None
pause_if_hot=ThermalPause()

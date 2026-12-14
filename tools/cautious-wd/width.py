# Does the cautious mask fraction / norm ratio depend on width? Pure-noise Muon updates with momentum 0.95.
import numpy as np, importlib.util, sys
spec=importlib.util.spec_from_file_location("noise",sys.argv[1]); 
src=open(sys.argv[1]).read().split("m,n=64,32")[0]; ns={}; exec(src,ns)
for m,n in [(32,32),(128,128),(256,256),(512,128)]:
    pl=ns['run'](m,n,0.02,0.28,False,0.95); ca=ns['run'](m,n,0.02,0.28,True,0.95)
    print(f"{m}x{n}: plain norm/sqrt(min dim) {pl[0]/np.sqrt(min(m,n)):.3f} cautious {ca[0]/np.sqrt(min(m,n)):.3f} ratio {ca[0]/pl[0]:.3f} mask {ca[2]:.3f}",flush=True)

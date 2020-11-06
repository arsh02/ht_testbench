"""
========
Inverter
========


Inverter model template The System Development Kit
Used as a template for all TheSyDeKick Entities.

Current docstring documentation style is Numpy
https://numpydoc.readthedocs.io/en/latest/format.html

This text here is to remind you that documentation is iportant.
However, youu may find it out the even the documentation of this 
entity may be outdated and incomplete. Regardless of that, every day 
and in every way we are getting better and better :).

Initially written by Marko Kosunen, marko.kosunen@aalto.fi, 2017.

"""

import os
import sys
if not (os.path.abspath('../../thesdk') in sys.path):
    sys.path.append(os.path.abspath('../../thesdk'))

from thesdk import *
from rtl import *
from spice import *
import scipy.signal as sig
import matplotlib.pyplot as plt
from NR_signal_generator import *
from ht_chip import *
from signal_analyser import *
import numpy as np
import scipy.interpolate as inter

class ht_testbench(rtl,spice,thesdk):
    @property
    def _classfile(self):
        return os.path.dirname(os.path.realpath(__file__)) + "/"+__name__

    def __init__(self,*arg): 
       pass
    def init(self):
        pass #Currently nohing to add

    def main(self):
        '''Guideline. Isolate python processing to main method.
        
        To isolate the interna processing from IO connection assigments, 
        The procedure to follow is
        1) Assign input data from input to local variable
        2) Do the processing
        3) Assign local variable to output

        '''
        pass
        inval=self.IOS.Members['A'].Data
        out=np.array(1-inval)
        if self.par:
            self.queue.put(out)
        self.IOS.Members['Z'].Data=out

    def run(self,*arg):
        '''Guideline: Define model depencies of executions in `run` method.

        '''
        pass
        if len(arg)>0:
            self.par=True      #flag for parallel processing
            self.queue=arg[0]  #multiprocessing.queue as the first argument
        if self.model=='py':
            self.main()
       
    def define_io_conditions(self):
        '''This overloads the method is called by run_rtl method. It defines the read/write conditions for the files

        '''
        # Input A is read to verilog simulation after 'initdone' is set to 1 by controller
        self.iofile_bundle.Members['A'].verilog_io_condition='initdone'
        # Output is read to verilog simulation when all of the outputs are valid, 
        # and after 'initdone' is set to 1 by controller
        self.iofile_bundle.Members['Z'].verilog_io_condition_append(cond='&& initdone')


if __name__=="__main__":
    import matplotlib.pyplot as plt
    from  ht_testbench import *
    from  ht_testbench.controller import controller as ht_testbench_controller
    import pdb
    #BWP=np.array([[[0,14,0,1],[0,14,0,1]],[[0,14,0,1],[1,14,0,1],[2,14,0,1]]])  #[mu, symbols, BW_low(0...1),BW_high(0...1)>BW_low]
    BWP=np.array([[[4,7,0,1]]])
    BW=np.array([200e6])
    mu=[0,0]
    #QAM="16QAM"
    QAM="64QAM"
    #QAM="256QAM"
    #QAM="4QAM"
    #QAM="BPSK" # Not for downlink
    #bits=np.array([0,0,0,1]*3816)

    bits=np.random.randint(2,size=1710*6)  
    bits2=np.random.randint(2,size=4752*6)
    bits3=np.random.randint(2,size=3738*6)
    #bits=np.random.randint(2,size=1710*4) 
    multi_bits=[bits]*len(BW)
    multi_bits =np.array([[bits2]])
    #multi_bits[0]=[]
    osr=1
    pdb.set_trace()
    gen=NR_signal_studio()
    gen.IOS.Members['A'].Data=BW
    gen.IOS.Members['B'].Data=osr
    gen.IOS.Members['C'].Data=BWP
    gen.IOS.Members['D'].Data=QAM
    gen.IOS.Members['E'].Data=multi_bits
    
    gen.run_gen()

    sig=gen.IOS.Members['Z'].Data
    
    chip=ht_chip()
    fs=gen.s_struct['Fs']
    Fs=fs*(3/1)
    Fc=1.5e6
    chip.IOS.Members['A'].Data=sig
    chip.IOS.Members['B'].Data=Fs
    chip.IOS.Members['C'].Data=Fc

    chip.run()

    s=chip.IOS.Members['Z'].Data
    #np.savetxt('signal.csv',test.s_struct["s"],delimiter=',')

    #plt.figure()
    #plt.plot(s[:,0],s[:,1])
    #plt.plot(s[:,0],s[:,2])
    #plt.show(block=False)
    
    #pdb.set_trace()
    #plt.figure()
    #S=np.fft.fft(s[:,1])
    #freq=np.fft.fftfreq(len(S))*Fs
    #plt.magnitude_spectrum(np.abs(S),Fs=Fs)
    #plt.show(block=False)

        
    #plt.figure()
    #plt.plot(sig[:,0],sig[:,1])
    #plt.plot(sig[:,0],sig[:,2])
    #plt.show(block=False)

    #print(test.EVM)
    #for i in range(0,BW.size):
    #   for j in range(0,len(BWP[i])):
    #       if  test.EVM[i].any():
    #           if test.EVM[i][j]!=0:
    #               plt.figure()
    #               plt.plot(test.rxDataSymbols[i][j].real,test.rxDataSymbols[i][j].imag,'o')
    #               plt.plot(test.cnstl[i][j].real,test.cnstl[i][j].imag,'o')
    #               plt.title("Carrier "+str(i+1)+", frame "+str(j+1))
    #               plt.show(block=False)
    
    #signal=np.transpose(np.vstack((sig[:,0],sig[:,1]+1j*sig[:,2])))
    signal=np.transpose(np.vstack((s[:,0],s[:,1]+1j*s[:,2])))

    pdb.set_trace() 
    analyser=signal_analyser()
    analyser.IOS.Members['in'].Data=signal
    #analyser.fs=fs
    analyser.fs=Fs
    analyser.run()

    #meas(s,Fs)
    #meas(sig,fs)
    a=plot_PSD(s,100,Fs)
    a=plot_PSD(sig,100,fs)
    pdb.set_trace()

    chip.IOS.Members['A'].Data=s
    chip.IOS.Members['B'].Data=fs
    chip.IOS.Members['C'].Data=-Fc

    chip.run()

    s=chip.IOS.Members['Z'].Data

    
    a=plot_PSD(s,100,fs)

    pdb.set_trace()

    print("tst")
  
 

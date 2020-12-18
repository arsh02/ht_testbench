"""
=================================
Hattrick Testbench (ht_testbench)
=================================

Testbench for Hatrick transmitter system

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
import plot_format
plot_format.set_style('isscc')

class ht_testbench(rtl,spice,thesdk):
    @property
    def _classfile(self):
        return os.path.dirname(os.path.realpath(__file__)) + "/"+__name__

    def __init__(self,*arg): 
       
        self.print_log(type='I', msg='Inititalizing %s' %(__name__)) 
        self.proplist = [ 'Rs' ];    # Properties that can be propagated from parent
        self.Rs =  100e6;            # Sampling frequency
        self.vdd = 1.0
        self.IOS=Bundle()
        self.model='py';             # Can be set externally, but is not propagated
        self.par= False              # By default, no parallel processing
        self.queue= []               # By default, no parallel processing
        self.IOS.Members['control_write']= IO() 
        # File for control is created in controller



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
        #BWP=np.array([[[0,14,0,1],[0,14,0,1]],[[0,14,0,1],[1,14,0,1],[2,14,0,1]]])  #[mu, symbols, BW_low(0...1),BW_high(0...1)>BW_low]
        BWP=np.array([[[4,7,0,1]]])
        #BWP=np.array([[[4,7,0,1]],[[4,7,0,1]]])
        BW=np.array([200e6])
        #BW=np.array([200e6,200e6])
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
        #multi_bits =np.array([[bits2],[bits2]])
        multi_bits =np.array([[bits2]])
        #multi_bits[0]=[]
        osr=1

        #pdb.set_trace()
        gen=NR_signal_studio()
        chip1=ht_chip()
        chip2=ht_chip()
        analyser=signal_analyser()

        chip1.IOS.Members['A']=gen.IOS.Members['Z']
        analyser.IOS.Members['in']=chip1.IOS.Members['Z']
        chip2.IOS.Members['A']=chip1.IOS.Members['Z']

        gen.IOS.Members['A'].Data=BW
        gen.IOS.Members['B'].Data=osr
        gen.IOS.Members['C'].Data=BWP
        gen.IOS.Members['D'].Data=QAM
        gen.IOS.Members['E'].Data=multi_bits

        gen.run_gen()
        
        fs=gen.s_struct['Fs']
        factor=int(2**4/1)
        Fs=fs*factor
        #Fc=1.5e9
        Fc=983040000
        chip1.IOS.Members['B'].Data=Fs
        chip1.IOS.Members['C'].Data=Fc

        chip2.IOS.Members['B'].Data=fs
        chip2.IOS.Members['C'].Data=-Fc

        analyser.fs=Fs
        analyser.nsamp=gen.NFFT_debug*factor
        analyser.window=True
        analyser.annotations = ['SFDR','SNR','SNDR','THD']

        loop=1

        if loop==1:
            self.res_loop("AM",5,10,gen,chip1,chip2,Fs,fs,Fc,BW)
        else:

            self.calc_EVM(gen,gen.IOS.Members['Z'])

            chip1.run()

            analyser.run()
            a=self.plot_PSD(chip1.IOS.Members['Z'].Data,100,Fs,sum(abs(BW)),Fc)
            #a=self.plot_PSD(sig,100,fs)
            chip2.run()
            self.calc_EVM(gen,chip2.IOS.Members['Z']) 
            a=self.plot_PSD(chip2.IOS.Members['Z'].Data,100,fs)


        pdb.set_trace()
        print("tst")
  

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


    def meas(self,x,Fs):
        #s=x.s_struct["s"]
        s=x[:,1]+1j*x[:,2]
        f,Pxx=sig.periodogram(s,Fs,return_onesided=False)

        y=Pxx
        fmin = -Fs/2
        fmax = Fs/2
        L = len(f)
        n1 = int(round((L-1)/Fs*fmin + (L+1)/2))
        n2 = int(round((L-1)/Fs * fmax + (L+1)/2))
        f_plot = f[n1-1:n2]
        y_plot = y[n1-1:n2]
        plt.figure()
        #plt.pcolormesh(t, f, Sxx)
        plt.plot(f_plot/(10**6),y_plot)
        plt.grid()
        plt.show()

    def res_loop(self,param,low,high,gen,chip_int,chip_decim,Fs,fs,Fc,BW):
        #pdb.set_trace()
        org_EVM=self.calc_EVM(gen,gen.IOS.Members['Z'],no_plot=1)[0]
        EVMs=[]
        res=np.arange(int(low),int(high)+1)
        org_list=[]
        cnstl_list=[]
        carrier_f_plot=[]
        carrier_y_plot=[]
        base_f_plot=[]
        base_y_plot=[]
        ACLR_list=[]
        org_bits=gen.gen_bits
        dem_bits=[]
        # Main loop
        for i in range(0,int(high)-int(low)+1):
            if param=="AM":
                chip_int.am_res=res[i]
            elif param=="phase":
                chip_int.phase_res=res[i]

            chip_int.run()

            carrier_f,carrier_y,ACLR=self.plot_PSD(chip_int.IOS.Members['Z'].Data,100,Fs,sum(abs(BW)),Fc,no_plot=1)
            carrier_f_plot.append(carrier_f)
            carrier_y_plot.append(carrier_y)
            ACLR_list.append(ACLR)
            chip_decim.run()
            EVM,org_cnstl,cnstl=self.calc_EVM(gen,chip_decim.IOS.Members['Z'],no_plot=1)
            dem_bits.append(gen.dem_bits)
            EVMs.append(EVM)
            org_list.append(org_cnstl)
            cnstl_list.append(cnstl)
            base_f,base_y=self.plot_PSD(chip_decim.IOS.Members['Z'].Data,100,fs,no_plot=1)
            base_f_plot.append(base_f)
            base_f_plot.append(base_f)
            
        #pdb.set_trace()
        # Plots of data
        fig,ax=plt.subplots()
        for i in range(0,len(carrier_f_plot)):
            plt.plot(carrier_f_plot[i],carrier_y_plot[i],label=str(int(res[i]))+" bits")
        plt.grid(b=True)
        plt.title("Signal spectrum")
        plt.xlabel("Frequenzy [MHz]")
        plt.ylabel("PSD [dB]")
        plt.legend()
        plt.show(block=False)
        #pdb.set_trace()
        fig,ax=plt.subplots()
        EVMs=np.conjugate(EVMs)
        for i in range(0,len(EVMs[0])):
            plt.plot(res,EVMs[:,i]*100,label=str(int(i+1))+" carrier")
        plt.grid(b=True)
        plt.title("EVM")
        plt.xlabel("# bits")
        plt.ylabel("EVM [%]")
        plt.legend()
        plt.show(block=False)
        fig,ax=plt.subplots()
        pdb.set_trace()
        for i in range(0,len(org_bits)):
            error_vec=[]
            for j in range(0,len(dem_bits)):
                er=(dem_bits[j][i][0]==org_bits[i][0])
                er=len(er[er==False])
                error_vec.append((er/len(org_bits[i][0]))*100)
            pdb.set_trace()
            error_vec=np.array(error_vec)
            error_vec[error_vec==0]=-10
            plt.plot(res,error_vec,label=str(int(i+1))+" carrier")
        plt.grid(b=True)
        plt.title("Bit Error")
        plt.xlabel("# resolution bits")
        plt.ylabel("BER [%]")
        plt.legend()
        plt.show(block=False)

#        fig,ax=plt.subplots()
#        #pdb.set_trace()
#        for i in range(0,len(EVMs[0])):
#            plt.plot(res,(EVMs[:,i]*100)/org_EVM[i],label=str(int(i+1))+" carrier")
#        plt.grid(b=True)
#        plt.title("EVM/ EVM of generator")
#        plt.xlabel("# bits")
#        plt.ylabel("EVM / EVM ")
#        plt.legend()
#        plt.show(block=False)
#
        #pdb.set_trace()

        fig,ax=plt.subplots()
        if len(ACLR_list[0])==3:
            plt.plot(res,(np.array(ACLR_list).T[0]+np.array(ACLR_list).T[2])/2,label="Next to carrier")
        if len(ACLR_list[0])>=5:
            plt.plot(res,(np.array(ACLR_list).T[1]+np.array(ACLR_list).T[3])/2,label="Next to carrier")            
            plt.plot(res,(np.array(ACLR_list).T[0]+np.array(ACLR_list).T[4])/2,label="Over one")

        plt.grid(b=True)
        plt.title("ACLR")
        plt.xlabel("# bits")
        plt.ylabel("ACLR [dB]")
        plt.legend()
        plt.show(block=False)
        pdb.set_trace()

        a=4


    def plot_PSD(self,x,a,*arg,no_plot=0):
        BW=0
        if len(arg)>=1:
            Fs=int(arg[0])
            #s=x.s_struct["s"]
            #s=x[:,1]+x[:,2]
            s=x[:,1]+1j*x[:,2]
            #BW=x.BW[0]
        else:
            Fs = int(Fs)
            #s=x.s_struct["s"]
            s=x[:,1]+1j*x[:,2]
            #BW=x.BW
        
        if len(arg)>=3:
            BW=int(arg[1])
            Fc=int(arg[2])

        #s=x.NRfilter(Fs,s,BW,x.osr)
        Lsegm_perc = 10
        Fs_given = 0
        plot_color = 'k'
        win_type = 'tukey'
        param = 1
        overlap_perc = 50

        Fs_given = 1
        
        fmin = -Fs/2
        fmax = Fs/2

        Lsegm_perc = a
        a=len(s)
        Lsegm = round(len(s)*Lsegm_perc/100)
        noverlap = round(Lsegm * overlap_perc/100)
        win=sig.tukey(Lsegm,param)
        f,Pxx=sig.welch(np.real(s),Fs,win,Lsegm,noverlap=noverlap,detrend=False, return_onesided=True)
        #pdb.set_trace()
        
        y=10*np.log10(Pxx/max(Pxx))


        
        L = len(f)
        n1 = round((L-1)/Fs*fmin + (L+1)/2)
        n2 = round((L-1)/Fs * fmax + (L+1)/2)
        f_plot = f[n1-1:n2]
        y_plot = y[n1-1:n2]

        o=f_plot.argsort()
        if no_plot==0:
            fig,ax=plt.subplots()
            plt.plot(f_plot[o]/(10**6),y_plot[o])
            plt.grid(b=True)
            plt.title("Signal spectrum")

        #pdb.set_trace()
        if BW!=0:
            ACLR=[]
            matrix=np.transpose(np.vstack((f,Pxx)))
            matrix=matrix[matrix[:,0].argsort()]
            l=(np.abs(matrix[:,0]-(Fc-0.5*BW))).argmin()
            h=(np.abs(matrix[:,0]-(Fc+0.5*BW))).argmin()
            chpow=np.mean(matrix[l:h,1])

            ncarrier=(max(f)-min(f))/BW
            if ncarrier>=5 and max(f)>Fc+2.5*BW and min(f)<Fc-2.5*BW:
                ncarrier=5
            elif ncarrier>=3 and max(f)>=Fc+1.5*BW and min(f)<=Fc-1.5*BW:
                ncarrier=3
            else:
                ncarrier=0

            for i in range(-int(np.floor(ncarrier/2)),int(np.floor(ncarrier/2)+1)):
                l=(np.abs(matrix[:,0]-(Fc+(i-0.5)*BW))).argmin()
                h=(np.abs(matrix[:,0]-(Fc+(i+0.5)*BW))).argmin()
                ac=np.mean(matrix[l:h,1])/chpow
                ACLR.append(10*np.log10(ac))
                #ax.bar((Fc+i*BW)/(10**6),10*np.log10(ac),BW/(10**6))
                if no_plot==0:
                    ax.hlines(10*np.log10(ac),(Fc+(i-0.5)*BW)/(10**6),(Fc+(i+0.5)*BW)/(10**6),label=str(ac),colors='r',zorder=10)
                    ax.text(x=(Fc+(i-0.5)*BW)/(10**6),y=10*np.log10(ac)+3,s=str(round(10*np.log10(ac),2)),fontsize='small',color='r')
        if no_plot==0:
            plt.show(block=False)
        if no_plot==0:
            if BW !=0:
                return fig, ACLR
            return fig
        else:
            if BW!=0:
                return f_plot[o]/(10**6),y_plot[o], ACLR
            else:
                return f_plot[o]/(10**6),y_plot[o]


    def calc_EVM(self,gen,sig,no_plot=0):

        gen.IOS.Members['F']=sig
        gen.run_dem()
        gen.run_EVM()
        print(gen.EVM)

        if no_plot==0:
            for i in range(0,gen.BW.size):
               for j in range(0,len(gen.BWP[i])):
                   if  gen.EVM[i].any():
                       if gen.EVM[i][j]!=0:
                           plt.figure()
                           plt.plot(gen.rxDataSymbols[i][j].real,gen.rxDataSymbols[i][j].imag,'o')
                           plt.plot(gen.cnstl[i][j].real,gen.cnstl[i][j].imag,'o')
                           plt.title("Carrier "+str(i+1)+", frame "+str(j+1))
                           plt.show(block=False)

        return gen.EVM, gen.cnstl,gen.rxDataSymbols


if __name__=="__main__":
    import matplotlib.pyplot as plt
    from  ht_testbench import *
    from  ht_testbench.controller import controller as ht_testbench_controller
    import pdb
  
    test=ht_testbench()
    test.run()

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
    #signal=np.transpose(np.vstack((s[:,0],s[:,1]+1j*s[:,2])))
    #signal=np.transpose(np.vstack((s[:,0],s[:,1]+s[:,2])))


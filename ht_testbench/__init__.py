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

class ht_testbench(thesdk):
    """
    """

    @property
    def _classfile(self):
        return os.path.dirname(os.path.realpath(__file__)) + "/"+__name__

    def __init__(self,*arg): 
        """ The attributes and paremeters of the class

        Attributes
        ----------
        BW : array of integers
            Bandwidth(s) of carrier(s)
        BWP : array of arrays
            Bandwidth part of corresponding carrier. [a,b,c,d]
            where a=numerology,b=number of OFDM symbols, c=lowest used frequency of bandwidth in %
            d=highest used frequency of bandwidth in %, 0=<c<d=<1.
        QAM : string
            Modulation type for signal generation (BPSK (Not in NR standard), 4QAM, 16QAM, 64QAM or 256QAM)
        ors : integer
            Oversampling rate for signal generation
        Fc : integer
            Carrier frequency
        factor : integer
            Factor for resampling. Preferably 2^x for stabel functionality
        in_bits: array of arrays
            Input bits for corresponding carriers
        am_resolution_tran : integer
            Number of bits for amplitude resolution of transmitter
        phase_resolution_tran : integer
            Number of bits for phase resolution of transmitter
        am_resolution_rec : integer
            Number of bits for amplitude resolution of reciever
        phase_resolution_rec : integer
            Number of bits for phase resolution of reciever
        modulation : string
            Modulation type of transmitter. (cartesian , polar , outphasing , multi_outphasing)

        """

        self.print_log(type='I', msg='Inititalizing %s' %(__name__)) 
        self.proplist = [ 'Rs', 'BW','BWP', 'QAM', ];    # Properties that can be propagated from parent
        self.Rs =  100e6;            # Sampling frequency
        self.IOS = Bundle()
        self.model = 'py';             # Can be set externally, but is not propagated
        self.par = False              # By default, no parallel processing
        self.queue = []               # By default, no parallel processing
        # These are the parameters. 
        self.BWP = np.array([[[4,7,0,1]]])
        self.QAM = "64QAM"
        self.osr = 1
        self.Fc = 983040000
        self.factor = int(2**4/1)
        self.BW = np.array([200e6])
        #self.in_bits = np.array([[np.random.randint(2,size=4752*6)]])
        self.in_bits = np.array([["max"]])

        self.am_resolution_tran=10
        self.phase_resolution_tran=10
        self.am_resolution_rec=10
        self.phase_resolution_rec=10
        self.modulation='cartesian'  # cartesian , polar , outphasing , multi_outphasing 
        #self.loop = True

        self.init()

    def init(self):
        ''' Initialize the structure here. This can be called again if needed.
             
        '''
        #pdb.set_trace()
        self.gen=NR_signal_generator(self)
        

        self.chip_transmitter=ht_chip()
        self.chip_transmitter.init_params(Fc=self.Fc,modulation=self.modulation,factor=self.factor,am_resolution=self.am_resolution_tran,phase_resolution=self.phase_resolution_tran )
        self.chip_receiver=ht_chip()
        self.chip_receiver.init_params(Fc=-self.Fc,modulation=self.modulation,factor=(1/self.factor),am_resolution=self.am_resolution_rec,phase_resolution=self.phase_resolution_rec,mode='rec' )

        self.analyser=signal_analyser()

        #IO connections. No parameters here.
        self.chip_transmitter.IOS.Members['in']=self.gen.IOS.Members['out']
        self.analyser.IOS.Members['in']=self.chip_transmitter.IOS.Members['out']
        self.chip_receiver.IOS.Members['in']=self.chip_transmitter.IOS.Members['out']
        self.gen.IOS.Members['in_dem']=self.chip_receiver.IOS.Members['out']
        #self.gen.IOS.Members['in_dem']=self.gen.IOS.Members['out']


    def main(self):
        '''Guideline. Isolate python processing to main method.
        
        To isolate the interna processing from IO connection assigments, 
        The procedure to follow is
        1) Assign input data from input to local variable
        2) Do the processing
        3) Assign local variable to output

        '''
        self.gen.run_gen()
        self.chip_transmitter.run()
        self.Fs= self.gen.s_struct['Fs']*self.factor
        self.analyser.fs=self.gen.s_struct['Fs']*self.factor
        self.analyser.nsamp=self.gen.NFFT_debug*self.factor
        self.analyser.window=True
        self.analyser.annotations = ['SFDR','SNR','SNDR','THD']

        #self.analyser.run()
        self.chip_receiver.run()
        self.gen.run_dem()
        self.gen.run_EVM()
#        if self.loop:
#            self.res_loop("AM",5,10,self.gen,self.chip_transmitter,self.chip_receiver,self.Fs,self._fs,self.Fc,self.BW)
#        else:
#
#            # No analysis ibn run method
#            self.calc_EVM(self.gen,self.gen.IOS.Members['Z'])
#
#            self.chip_transmitter.run()
#
#            self.analyser.run()
#            # No plot is run method
#            a=self.plot_PSD(self.chip_transmitter.IOS.Members['Z'].Data,100,self.Fs,sum(abs(self.BW)),self.Fc)
#            #a=self.plot_PSD(sig,100,fs)
#            self.chip_receiver.run()
#
#            # No postporicessing in run method
#            self.calc_EVM(self.gen,self.chip_receiver.IOS.Members['Z']) 
#            # No plotting in run method 
#            a=self.plot_PSD(self.chip_receiver.IOS.Members['Z'].Data,100,self._fs)

    def run(self,*arg):
        '''Guideline: Define model depencies of executions in `run` method.

        '''
        if len(arg)>0:
            self.par=True      #flag for parallel processing
            self.queue=arg[0]  #multiprocessing.queue as the first argument
        if self.model=='py':
            self.main()
       
#    def meas(self,**kwargs):
#        """ Method for, yes actually what?
#
#            Parameters
#            ----------
#            x : array_like 
#                What is this
#
#            Example
#            -------
#            meas(x=obj)
#
#        """
#        x=kwargs.get('x')
#        #s=x.s_struct["s"]
#        s=x[:,1]+1j*x[:,2]
#        f,Pxx=sig.periodogram(s,self.Fs,return_onesided=False)
#
#        y=Pxx
#        fmin = -self.Fs/2
#        fmax = self.Fs/2
#        L = len(f)
#        n1 = int(round((L-1)/self.Fs*fmin + (L+1)/2))
#        n2 = int(round((L-1)/self.Fs * fmax + (L+1)/2))
#        f_plot = f[n1-1:n2]
#        y_plot = y[n1-1:n2]
#        plt.figure()
#        #plt.pcolormesh(t, f, Sxx)
#        plt.plot(f_plot/(10**6),y_plot)
#        plt.grid()
#        plt.show()
#
#    def res_loop(self,param,low,high,gen,chip_int,chip_decim,Fs,fs,Fc,BW):
#
#        # NO plotting and running in the same loop
#        org_EVM=self.calc_EVM(self.gen,self.gen.IOS.Members['Z'],no_plot=1)[0]
#        EVMs=[]
#        res=np.arange(int(low),int(high)+1)
#        org_list=[]
#        cnstl_list=[]
#        carrier_f_plot=[]
#        carrier_y_plot=[]
#        base_f_plot=[]
#        base_y_plot=[]
#        ACLR_list=[]
#        org_bits=gen.gen_bits
#        dem_bits=[]
#        # Main loop
#        for i in range(0,int(high)-int(low)+1):
#            if param=="AM":
#                chip_int.am_res=res[i]
#            elif param=="phase":
#                chip_int.phase_res=res[i]
#
#            chip_int.run()
#
#            carrier_f,carrier_y,ACLR=self.plot_PSD(chip_int.IOS.Members['Z'].Data,100,self.Fs,sum(abs(self.BW)),self.Fc,no_plot=1)
#            carrier_f_plot.append(carrier_f)
#            carrier_y_plot.append(carrier_y)
#            ACLR_list.append(ACLR)
#            chip_decim.run()
#            EVM,org_cnstl,cnstl=self.calc_EVM(self.gen,chip_decim.IOS.Members['Z'],no_plot=1)
#            dem_bits.append(gen.dem_bits)
#            EVMs.append(EVM)
#            org_list.append(org_cnstl)
#            cnstl_list.append(cnstl)
#            base_f,base_y=self.plot_PSD(chip_decim.IOS.Members['Z'].Data,100,self._fs,no_plot=1)
#            base_f_plot.append(base_f)
#            base_f_plot.append(base_f)
#            
#        fig,ax=plt.subplots()
#        for i in range(0,len(carrier_f_plot)):
#            plt.plot(carrier_f_plot[i],carrier_y_plot[i],label=str(int(res[i]))+" bits")
#        plt.grid(b=True)
#        plt.title("Signal spectrum")
#        plt.xlabel("Frequenzy [MHz]")
#        plt.ylabel("PSD [dB]")
#        plt.legend()
#        plt.show(block=False)
#        #pdb.set_trace()
#        fig,ax=plt.subplots()
#        EVMs=np.conjugate(EVMs)
#        for i in range(0,len(EVMs[0])):
#            plt.plot(res,EVMs[:,i]*100,label=str(int(i+1))+" carrier")
#        plt.grid(b=True)
#        plt.title("EVM")
#        plt.xlabel("# bits")
#        plt.ylabel("EVM [%]")
#        plt.legend()
#        plt.show(block=False)
#        fig,ax=plt.subplots()
#        pdb.set_trace()
#        for i in range(0,len(org_bits)):
#            error_vec=[]
#            for j in range(0,len(dem_bits)):
#                er=(dem_bits[j][i][0]==org_bits[i][0])
#                er=len(er[er==False])
#                error_vec.append((er/len(org_bits[i][0]))*100)
#            pdb.set_trace()
#            error_vec=np.array(error_vec)
#            error_vec[error_vec==0]=-10
#            plt.plot(res,error_vec,label=str(int(i+1))+" carrier")
#        plt.grid(b=True)
#        plt.title("Bit Error")
#        plt.xlabel("# resolution bits")
#        plt.ylabel("BER [%]")
#        plt.legend()
#        plt.show(block=False)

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

#        fig,ax=plt.subplots()
#        if len(ACLR_list[0])==3:
#            plt.plot(res,(np.array(ACLR_list).T[0]+np.array(ACLR_list).T[2])/2,label="Next to carrier")
#        if len(ACLR_list[0])>=5:
#            plt.plot(res,(np.array(ACLR_list).T[1]+np.array(ACLR_list).T[3])/2,label="Next to carrier")            
#            plt.plot(res,(np.array(ACLR_list).T[0]+np.array(ACLR_list).T[4])/2,label="Over one")
#        plt.grid(b=True)
#        plt.title("ACLR")
#        plt.xlabel("# bits")
#        plt.ylabel("ACLR [dB]")
#        plt.legend()
#        plt.show(block=False)
#
#        a=4
#

#    def plot_PSD(self,x,a,*arg,no_plot=0):
#        BW=0
#        if len(arg)>=1:
#            Fs=int(arg[0])
#            #s=x.s_struct["s"]
#            #s=x[:,1]+x[:,2]
#            s=x[:,1]+1j*x[:,2]
#            #BW=x.BW[0]
#        else:
#            Fs = int(Fs)
#            #s=x.s_struct["s"]
#            s=x[:,1]+1j*x[:,2]
#            #BW=x.BW
#        
#        if len(arg)>=3:
#            BW=int(arg[1])
#            self.Fc=int(arg[2])
#
#        #s=x.NRfilter(Fs,s,BW,x.self.osr)
#        Lsegm_perc = 10
#        Fs_given = 0
#        plot_color = 'k'
#        win_type = 'tukey'
#        param = 1
#        overlap_perc = 50
#
#        Fs_given = 1
#        
#        fmin = -Fs/2
#        fmax = Fs/2
#
#        Lsegm_perc = a
#        a=len(s)
#        Lsegm = round(len(s)*Lsegm_perc/100)
#        noverlap = round(Lsegm * overlap_perc/100)
#        win=sig.tukey(Lsegm,param)
#        f,Pxx=sig.welch(np.real(s),Fs,win,Lsegm,noverlap=noverlap,detrend=False, return_onesided=True)
#        
#        y=10*np.log10(Pxx/max(Pxx))
#        
#        L = len(f)
#        n1 = round((L-1)/Fs*fmin + (L+1)/2)
#        n2 = round((L-1)/Fs * fmax + (L+1)/2)
#        f_plot = f[n1-1:n2]
#        y_plot = y[n1-1:n2]
#
#        o=f_plot.argsort()
#        if no_plot==0:
#            fig,ax=plt.subplots()
#            plt.plot(f_plot[o]/(10**6),y_plot[o])
#            plt.grid(b=True)
#            plt.title("Signal spectrum")
#
#        #pdb.set_trace()
#        if BW!=0:
#            ACLR=[]
#            matrix=np.transpose(np.vstack((f,Pxx)))
#            matrix=matrix[matrix[:,0].argsort()]
#            l=(np.abs(matrix[:,0]-(self.Fc-0.5*BW))).argmin()
#            h=(np.abs(matrix[:,0]-(self.Fc+0.5*BW))).argmin()
#            chpow=np.mean(matrix[l:h,1])
#
#            ncarrier=(max(f)-min(f))/BW
#            if ncarrier>=5 and max(f)>self.Fc+2.5*BW and min(f)<self.Fc-2.5*BW:
#                ncarrier=5
#            elif ncarrier>=3 and max(f)>=self.Fc+1.5*BW and min(f)<=self.Fc-1.5*BW:
#                ncarrier=3
#            else:
#                ncarrier=0
#
#            for i in range(-int(np.floor(ncarrier/2)),int(np.floor(ncarrier/2)+1)):
#                l=(np.abs(matrix[:,0]-(self.Fc+(i-0.5)*BW))).argmin()
#                h=(np.abs(matrix[:,0]-(self.Fc+(i+0.5)*BW))).argmin()
#                ac=np.mean(matrix[l:h,1])/chpow
#                ACLR.append(10*np.log10(ac))
#                #ax.bar((self.Fc+i*BW)/(10**6),10*np.log10(ac),BW/(10**6))
#                if no_plot==0:
#                    ax.hlines(10*np.log10(ac),(self.Fc+(i-0.5)*BW)/(10**6),(self.Fc+(i+0.5)*BW)/(10**6),label=str(ac),colors='r',zorder=10)
#                    ax.text(x=(self.Fc+(i-0.5)*BW)/(10**6),y=10*np.log10(ac)+3,s=str(round(10*np.log10(ac),2)),fontsize='small',color='r')
#        if no_plot==0:
#            plt.show(block=False)
#        if no_plot==0:
#            if BW !=0:
#                return fig, ACLR
#            return fig
#        else:
#            if BW!=0:
#                return f_plot[o]/(10**6),y_plot[o], ACLR
#            else:
#                return f_plot[o]/(10**6),y_plot[o]
#

    def calc_EVM(self,**kwargs):
        """ Method for printing/return EVM and plotting/return constellation points of testbecnch's signal

            Parameters
            ----------
            no_plot : binary (0,1) 
               if 0, constellation points are plotted.
               if 1, no plotting occures

            Example
            -------
            self.calc_EVM(no_plot=1)

        """


        #self.gen.IOS.Members['F']=sig
        #self.gen.run_dem()
        #self.gen.run_EVM()
        print(self.gen.EVM)
        no_plot=0
        if 'no_plot' in kwargs:
            no_plot=kwargs.get('no_plot')
        
        if no_plot==0:
            for i in range(0,self.gen.BW.size):
               for j in range(0,len(self.gen.BWP[i])):
                   if  self.gen.EVM[i].any():
                       if self.gen.EVM[i][j]!=0:
                           plt.figure()
                           plt.plot(self.gen.rxDataSymbols[i][j].real,self.gen.rxDataSymbols[i][j].imag,'o')
                           plt.plot(self.gen.cnstl[i][j].real,self.gen.cnstl[i][j].imag,'o')
                           plt.title("Carrier "+str(i+1)+", frame "+str(j+1))
                           plt.show(block=False)

        return self.gen.EVM, self.gen.cnstl,self.gen.rxDataSymbols


if __name__=="__main__":
    import matplotlib.pyplot as plt
    from  ht_testbench import *
    from  ht_testbench.controller import controller as ht_testbench_controller
    import pdb

    # Testbench initialization
    test=ht_testbench()
    # Set testbench parameters here for some basic test
    # You may write additional simulation sctipts to other files
    # or provide control for paramaters through invogation parameters.
    test.BWP=np.array([[[4,7,0,1]],[[4,7,0,1]]])
    test.QAM="64QAM"
    test.loop = False
    test.init()

    # Then run it
    test.run()
    input()



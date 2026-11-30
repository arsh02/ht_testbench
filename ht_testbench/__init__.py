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
import gc
import multiprocessing as ctx

import scipy.signal as sig
import matplotlib.pyplot as plt
from NR_signal_generator import *
from ht_chip import *
from receiver import *
#from transmitter_simple import *
from signal_analyser import *
import plot_PSD as plot_PSD
import csv
import numpy as np
import scipy.interpolate as inter
from scipy import fft as scpy_fft
import plot_format

plot_format.set_style('isscc')
#plt.rcParams['figure.figsize'] = (3.2,2.3)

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
        self.proplist = [ 'Rs', 'BW','BWP', 'QAM', 'interp_factor','new_model','Rs_rf_multiplier','phase_br2inv','LSBthermo' ,'static_NL','only_static_NL','sigma_noise', 'Rs_rf', 'file_dir', 'DCErrFix', 'noise_seed', 'delay_wN', 'phi1_delay','phi2_delay',  'wN_idx', 'meas_sim', 'meas_avg', 'chip_id', 'fine_br', 'use_predisttsp','use_predistoca', 'use_cnoise', 'show_plots', 'force_algo', 'auto_save', 'save_fig', 'comb_sim', 'static_amp_NL', 'used_algo', 'oca_version', 'reintro_noise', 'reintro_wgt_delta', 'reintro_noise_seed', 'reintro_noise_sigma', 'element_toggle_count', 'tsp_combo_size', 'quantized_ideal', 'rlsim_output'];    # Properties that can be propagated from parent

        self.Rs =  100e6;            # Sampling frequency

        self.IOS = Bundle()
        self.model = 'py';             # Can be set externally, but is not propagated
        self.par = False              # By default, no parallel processing
        self.queue = []               # By default, no parallel processing
        # These are the parameters. 
        self.BWP = np.array([[[3,4,0,1]]])
        self.QAM = "64QAM"
        self.osr = 1
        self.Fc =13*10**9
        self.BW = np.array([200e6])
        self.interp_factor = int(2**4*(200e6/ self.BW[0])) 
        #self.interp_factor = int(2**4*(200e6/ self.BW[0])) 

        self.Rs_bb = 0 # This is the sampling frequency from Rs_bb
        self.Rs_rf = 4e9
        self.in_bits = np.array([["max"]])

        self.EVM = 0 # For parallel sim
        self.ACLR = 0 # For parallel sim
        self.BER = 0 # For parallel sim
   
        self.file_dir   = ""
        self.auto_save  = ""
        self.save_fig   = ""

        self.TF         =[]
        self.INL        =[]
        self.DNL        =[]
        self.FOM        =[]
        self.X_axs      =[]
        self.Y_axs      =[]
        
        self.FIR_ACLR   = 0

        self.am_resolution          = 2
        self.phase_resolution       = 7
        self.am_resolution_rec      = 10
        self.phase_resolution_rec   = 10
        self.modulation             ='outphasing'  # cartesian , polar , outphasing , multi_outphasing 
        
        self.phi1_delay             = 0 
        self.phi2_delay             = 0 
        self.amp_delay              = 0 
        self.noise_seed             = 2
        self.sigma_noise            = 1

        self.delay_wN               = []
        self.wN_idx                 = 0

        self.meas_sim               = False
        self.meas_avg               = False
        self.chip_id                = 'chipv1'
        self.fine_br                = ''
        
        self.LSBthermo              = False
        self.static_NL              = False
        self.quantized_ideal        = False
        self.static_amp_NL          = False
        self.only_static_NL         = False
        self.DCErrFix               = False
        self.use_predisttsp         = False
        self.use_predistoca         = False
        self.force_algo             = False
        self.use_cnoise             = False
        self.show_plots             = False
        self.comb_sim               = False
        self.reintro_noise          = False
        self.reintro_wgt_delta      = None
        self.reintro_noise_seed     = 0
        self.reintro_noise_sigma    = 4
        self.element_toggle_count           = 2
        self.tsp_combo_size         = 2
        self.rlsim_output           = False

        self.used_algo              = ''
        self.oca_version            = ''
        self.Rs_rf_multiplier       = 2**10 #11# 2**10 # Multiplier used in PM for calculating Rs_sim from Rs_Rf
        #self.loop                  = True
        self.new_model              = True
        
        # Flags for plotting
        self.plot_time              = False #True 
        self.plot_freq              = False #True
        #self.init()

        self.include_ht_digital=False
        self.include_mem=False
        self.write_using_SPI=False

        if len(arg)>=1:
            parent=arg[0]
            self.copy_propval(parent,self.proplist)
            self.parent =parent;

    def init(self):
        ''' Initialize the structure here. This can be called again if needed.
             
        '''
        # Signal Generator Initialization
        self.gen=NR_signal_generator(self)
        # Transmitter Initialization
        self.chip_transmitter=ht_chip(self)
        self.chip_transmitter.new_model = self.new_model
                
        
         
        ## SCS Modules
        #self.interpolator_probe = self.chip_transmitter.scs.interpolator 
        #scs_converter = self.chip_transmitter.scs.converter
        ## Phase Modulator
        #phase_modulator = self.chip_transmitter.phase_modulator
        
        #self.chip_transmitter.init(Fc=self.Fc,modulation=self.modulation,factor=self.factor,am_resolution=self.am_resolution_tran,phase_resolution=self.phase_resolution_tran, mode='tran' )
        #if self.new_model==False:
        #    self.chip_transmitter.init(Fc=self.Fc,modulation=self.modulation,factor=self.factor,am_resolution=self.am_resolution_tran,phase_resolution=self.phase_resolution_tran, mode='tran' )
        #
        # [TODO] Sort out differences 
        if self.new_model!=True:
            self.gen.include_time_vector=1
            self.chip_receiver=receiver()
            self.chip_receiver.init_params(Fc=-self.Fc,modulation=self.modulation,factor=(1/self.interp_factor),am_resolution=self.am_resolution_rec,phase_resolution=self.phase_resolution_rec,mode='rec' )
            #self.chip_receiver = receiver(self)
        else:
            self.gen.norm='amp'
            self.chip_receiver=receiver(self)

        #self.chip_transmitter.IOS.Members['bb_data_in']=self.gen.IOS.Members['out']
        self.gen.IOS.Members['out']=self.chip_transmitter.IOS.Members['bb_data_in']
        ### Probing to SCS 
        ## Interpolator out signal
        #self.interpolator_Iout = self.chip_transmitter.scs.interpolator.IOS.Members['interpolator_I_out'] 
        #self.interpolator_Qout = self.chip_transmitter.scs.interpolator.IOS.Members['interpolator_Q_out'] 
        ## Conversion out signal
         

        self.chip_receiver.IOS.Members['sig_in']=self.chip_transmitter.IOS.Members['rf_out']

        #self.chip_transmitter.IOS.Members['in']=self.gen.IOS.Members['out']
        #self.chip_receiver.IOS.Members['in']=self.chip_transmitter.IOS.Members['out']
        self.gen.IOS.Members['in_dem']=self.chip_receiver.IOS.Members['out']
        

    def main(self):
        '''Guideline. Isolate python processing to main method.
        
        To isolate the interna processing from IO connection assigments, 
        The procedure to follow is
        1) Assign input data from input to local variable
        2) Do the processing
        3) Assign local variable to output

        '''
        ## connections for the old model
        #self.chip_transmitter.init()               
        ## Initializing signals
        interpolator_sig = np.zeros((248845,3))
        
        ## Probing to Modules 
        # Interpolator probes
        if self.new_model==True:
            if self.include_ht_digital!= True:
                #interpolator_Iprobe = self.chip_transmitter.scs.interpolator.IOS.Members['interpolator_I_out'] 
                #interpolator_Qprobe = self.chip_transmitter.scs.interpolator.IOS.Members['interpolator_Q_out'] 
                # Conversion out probes
                converter_probe = self.chip_transmitter.scs.converter.IOS.Members['sig_out'] 
            # Phase Modulator probes
            phase_modulator_probe1 = self.chip_transmitter.phase_modulator.IOS.Members['pm_rf_sig1_out'] 
            phase_modulator_probe2 = self.chip_transmitter.phase_modulator.IOS.Members['pm_rf_sig2_out'] 
            # Power Amplifier probes
            power_amp_probe = self.chip_transmitter.power_amplifier.IOS.Members['pa_rf_sig_out']
        
        #self.gen.include_time_vector=1
        self.gen.seed = self.noise_seed if self.meas_sim else 37 
        self.gen.run_gen()

        #pdb.set_trace()
       ###Comment this stuff
        #self.gen.IOS.Members['out'].Data[np.where(self.gen.IOS.Members['out'].Data<0)] = -1*self.gen.IOS.Members['out'].Data[np.where(self.gen.IOS.Members['out'].Data<0)]
        #ii=self.gen.IOS.Members['out'].Data[:,1]
        #ii=ii/(1)*0.5+0.5 
        #self.gen.IOS.Members['out'].Data[:,1]=ii

        self.Rs_bb = self.gen.s_struct['Fs']
        #self.Rs_bb = (1e9/16)
        self.chip_transmitter.Rs_bb = self.Rs_bb # Propagate the rs_bb to the Transmitter
        print(f"Rs bb that is fed to the transmitter is = {self.Rs_bb}")
        
        #self.test1 = self.gen.IOS.Members['out'].Data
        #plot_PSD.plot_PSD(signal=self.test1[:,2].reshape(-1),Fc=0,Fs=self.Rs_bb, double_sided = True, f_span= 5.5*self.BW, BW=self.BW, zoom_plt=1,legend=self.modulation, PSD_min="dyn")
        #input("Press to continue")
        self.chip_transmitter.interp_factor = (self.Rs_rf/self.Rs_bb) #int(16*(200e6/np.abs(self.BW)))
        self.interp_factor = self.chip_transmitter.interp_factor 
        self.chip_transmitter.Rs_bb = self.Rs_bb
        self.chip_transmitter.run()
        
        
        if self.static_NL:
            # For ACLR calculation
            self.rf_signal  = self.chip_transmitter.IOS.Members['rf_out'].Data
            self.rf_signalN = self.chip_transmitter.IOS.Members['rf_outN'].Data
            self.rf_signalP = self.chip_transmitter.IOS.Members['rf_outP'].Data
            im_zeros        = np.zeros(len(self.rf_signal))
            if self.modulation == 'cartesian':
                self.rf_signal /= max(abs(self.rf_signal))
                self.rf_signalP /= max(abs(self.rf_signalP))
                self.rf_signalN /= max(abs(self.rf_signalN))
            
            self.rf_signal  = np.transpose(np.vstack((im_zeros, self.rf_signal, im_zeros)))
            self.rf_signalP = np.transpose(np.vstack((im_zeros, self.rf_signalP, im_zeros)))
            self.rf_signalN = np.transpose(np.vstack((im_zeros, self.rf_signalN, im_zeros)))
            if getattr(self, 'rlsim_output', False) and self.reintro_noise:
                self.rf_signalP_reintro = self.chip_transmitter.IOS.Members[
                    'rf_outP_reintro'].Data
                self.rf_signalP_reintro_repaired = (
                    self.chip_transmitter.IOS.Members[
                        'rf_outP_reintro_repaired'].Data)
                self.rf_signalP_reintro = np.transpose(np.vstack((
                    im_zeros, self.rf_signalP_reintro, im_zeros)))
                self.rf_signalP_reintro_repaired = np.transpose(np.vstack((
                    im_zeros, self.rf_signalP_reintro_repaired, im_zeros)))
            if self.DCErrFix:
                self.Fc     = self.chip_transmitter.Fc

        else:
            # For ACLR calculation
            self.rf_signal =  self.chip_transmitter.IOS.Members['rf_out'].Data
            im_zeros=np.zeros(len(self.rf_signal))
            self.rf_signal=np.transpose(np.vstack((im_zeros, self.rf_signal, im_zeros)))
        # Extract the sampling frequencies after running the transmitter
        self.Rs_rf = self.chip_transmitter.Rs_rf
        self.Rs_sim = self.chip_transmitter.Rs_sim
        if not self.DCErrFix: 
            self.Fc     = self.chip_transmitter.Fc
        #self.BW     = self.chip_transmitter.BW
        gc.collect()
        if self.new_model==True:
            #self.interpolator_sig = interpolator_Iprobe.Data[:] + 1j*interpolator_Qprobe.Data[:]
            #
            #self.converter_sig0 = converter_probe.Data[:,0]
            #self.converter_sig1 = converter_probe.Data[:,1]
            #self.converter_sig2 = converter_probe.Data[:,2]

            self.phase_mod_sig1 = phase_modulator_probe1.Data[:]
            self.phase_mod_sig2 = phase_modulator_probe2.Data[:]

            self.power_amp_sig = power_amp_probe.Data[:]
            #pdb.set_trace()
           
            self.plot_new_model()
        else:
            self.plot_old_model()

        ## Feed in the simulation sampling frequency from transmitter to the receiver end
        #self.chip_receiver.Rs_bb    = self.Rs_bb
        #self.chip_receiver.Rs_sim   = self.Rs_sim # Currently the receiver uses the higher simulation frequency everywhere
        #self.chip_receiver.run()
        #self.print_log(type='I', msg='Demodulating...')
        #self.ACLR=[]
        #self.gen.run_dem()
        #self.print_log(type='I', msg='...Done!')
        #self.print_log(type='I', msg='Calculating_ EVM...')
        #self.gen.run_EVM()
        #self.EVM, self.org_constellation, self.constellation = self.calc_EVM(no_plot=1)

        ##pdb.set_trace()
        #self.chip_receiver.Rs_bb    = self.Rs_bb
        #self.chip_receiver.Rs_sim   = self.Rs_sim
        #self.chip_receiver.IOS.Members['sig_in'].Data=self.rf_signalP
        #self.chip_receiver.run()
        #self.print_log(type='I', msg='Demodulating... for predistortion')
        #self.gen.IOS.Members['in_dem'].Data=self.chip_receiver.IOS.Members['out'].Data
        #self.gen.run_dem()
        #self.print_log(type='I', msg='...Done!')
        #self.print_log(type='I', msg='Calculating_ EVM...')
        #self.gen.run_EVM()
        #self.EVM, self.org_constellation, self.constellation = self.calc_EVM(no_plot=1)
        
        if self.par == True:
            if self.DCErrFix:
                self.Fc = self.chip_transmitter.phase_modulator.Fc
            if (getattr(self, 'rlsim_output', False)
                    and self.use_predisttsp and self.reintro_noise):
                self.ACLR, self.X_axs, self.Y_axs = self.calc_ACLRpar_rlsim()
                self.EVM = self.calc_EVMseq_rlsim()
                self.FOM = self._rlsim_fom_stack()
            else:
                self.ACLR, self.X_axs, self.Y_axs= self.calc_ACLRpar()
                self.EVM = self.calc_EVMseq()
                self.FOM=self.chip_transmitter.phase_modulator.fom
            self.BER = 0
            self.TF =self.chip_transmitter.phase_modulator.delay_tf
            self.INL=self.chip_transmitter.phase_modulator.inl
            self.DNL=self.chip_transmitter.phase_modulator.dnl
            self.Rs_bb=self.chip_transmitter.scs.interpolator.Rs_bb
            # interpolator exposes Rs_bb; RF rate lives on the chip/transmitter
            self.Rs_rf=self.chip_transmitter.Rs_rf
            self.interp_factor=self.chip_transmitter.scs.interpolator.interp_factor

        #self.print_log(type='I', msg='...Done!')
        #self.EVM, self.org_constellation, self.constellation = self.calc_EVM(no_plot=1)
        #self.BER    = self.calc_BER()
        #self.X_axs,self.Y_axs,self.ACLR= plot_PSD.plot_PSD(signal=self.chip_transmitter.IOS.Members['rf_out'].Data.reshape(-1),Fc=self.Fc,Fs=self.Rs_sim, double_sided=False, f_span= (3*500e6+self.Fc), BW=self.BW, zoom_plt=1,legend=self.modulation, PSD_min=-60, BW_conf=self.gen.BW_conf, ACLR_BW=self.gen.ACLR_BW, no_plot=1)

        if self.new_model == True:
            self.rf_signal=self.chip_transmitter.IOS.Members['rf_out'].Data
            im_zeros=np.zeros(len(self.rf_signal))
            self.rf_signal=np.transpose(np.vstack((im_zeros, self.rf_signal, im_zeros)))
        else:
            self.rf_signal=self.chip_transmitter.IOS.Members['rf_out'].Data

        #_ ,_,self.ACLR = plot_PSD.plot_PSD(signal=self.rf_signal[:,1].reshape(-1),Fc=self.Fc,Fs=self.Rs_sim, double_sided = True, f_span= 5.5*self.BW, BW=self.BW, zoom_plt=1,legend=self.modulation, PSD_min=-50, BW_conf=self.gen.BW_conf, ACLR_BW=self.gen.ACLR_BW, no_plot=0)
        #print(self.ACLR)
    def run(self,*arg):
        '''Guideline: Define model depencies of executions in `run` method.

        '''
        if len(arg)>0:
            self.par=True      #flag for parallel procesosing
            self.queue=arg[0]  #multiprocessing.queue as the first argument
        if self.model=='py':
            self.main()
            print("MAIN LOOP OF TESTBENCH ENDED")
            print(f"Parallel : {self.par}")
            if self.par == True:
                self.queue.put({'EVM' : self.EVM, 'ACLR' : self.ACLR, 'X_axs' : self.X_axs, 'Y_axs' : self.Y_axs, 'TF':self.TF, 'INL':self.INL, 'DNL':self.DNL, 'FOM':self.FOM, 'interp_factor':self.interp_factor, 'Rs_rf':self.Rs_rf, 'Rs_bb':self.Rs_bb})

    def calc_BER(self,**kwargs):
        #pdb.set_trace() 
        org_bits=(self.gen.gen_bits)
        dem_bits=(self.gen.dem_bits)
        for j in range(0,len(org_bits)):
            er=(dem_bits[j][0]==org_bits[j][0])
            er=len(er[er==False])
            BER = ((er/len(org_bits[j][0]))*100)
    
        #print('BER:', BER,'%')
        print(f"BER: {BER}%")
        return BER

       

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
        #text = f"EVM={Vself.gen.EVM[0]*100}%"
        text=f'EVM:{np.round(self.gen.EVM[0][0]*100,2)}%'
        print(text)
        self.print_log(type="I", msg=f"Calculating EVM")
        no_plot=0
        if 'no_plot' in kwargs:
            no_plot=kwargs.get('no_plot')
        if no_plot==0:
            for i in range(0,self.gen.BW.size):
               for j in range(0,len(self.gen.BWP[i])):
                   if  self.gen.EVM[i].any():
                       if self.gen.EVM[i][j]!=0:
                           #plt.ioff()
                           #fig = plt.figure()
                           #plt.figure(figsize=(1.8,1.8))
                           plt.xlim((-1.3,1.3))
                           plt.ylim((-1.3,1.3))
                           plt.xticks([-1,0,1])
                           plt.yticks([-1,0,1])
                           plt.plot(self.gen.rxDataSymbols[i][j].real,self.gen.rxDataSymbols[i][j].imag,'o')
                           plt.plot(self.gen.cnstl[i][j].real,self.gen.cnstl[i][j].imag,'o')
                           plt.title("EVM = "+ str(np.round(self.gen.EVM[0][0]*100,2))+"%")
                           #plt.text(0.025,0.975,text,usetex=plt.rcParams['text.usetex'],
                           #         horizontalalignment='left',verticalalignment='top',
                           #         multialignment='left',fontsize=plt.rcParams['legend.fontsize'],
                           #         fontweight='normal',transform=plt.gca().transAxes,
                           #         bbox=dict(boxstyle='square,pad=0',fc='#ffffffa0',ec='none'))
                           #plt.show(block=False)
                           if self.LSBthermo:
                               plt.savefig(f"EVM_LSBthermo_sigma{self.sigma_noise}_{int(self.BW[0]/1e6)}M.eps")
                           else:
                               plt.savefig(f"EVM_MSBthermo_sigma{self.sigma_noise}_{int(self.BW[0]/1e6)}M.eps")
                           #plt.close()
        return self.gen.EVM, self.gen.cnstl,self.gen.rxDataSymbols


    def calcEVMpar_func(self, rf_signal, return_evm ):
        self.print_log(type='I', msg='Receiver starting...')
        chip_receiver       = receiver(self)
        gen                 = NR_signal_generator(self)
        gen.seed            = self.noise_seed if self.meas_sim else 37 
        gen.norm            = 'amp'
        gen.run_gen()
        chip_receiver.Fc     = -self.Fc
        chip_receiver.Rs_bb  = self.Rs_bb
        chip_receiver.Rs_sim = self.Rs_sim 
        chip_receiver.IOS.Members['sig_in'].Data=rf_signal
        chip_receiver.run()
        self.print_log(type='I', msg='Demodulating...')
        gen.IOS.Members['in_dem'].Data= chip_receiver.IOS.Members['out'].Data
        gen.run_dem()
        self.print_log(type='I', msg='...Done!')
        self.print_log(type='I', msg='Calculating_ EVM...')
        gen.run_EVM()
        EVM = gen.EVM

        return_evm.put(EVM)


    def calc_EVMseq(self):
        return_evmorg   = ctx.Manager().Queue() 
        return_evmN     = ctx.Manager().Queue() 
        return_evmP     = ctx.Manager().Queue() 
        
        org             = ctx.Process(target= self.calcEVMpar_func, args=(self.rf_signal[:,1].reshape(-1), return_evmorg)) 
        wN              = ctx.Process(target= self.calcEVMpar_func, args=(self.rf_signalN[:,1].reshape(-1), return_evmN)) 
        wPre            = ctx.Process(target= self.calcEVMpar_func, args=(self.rf_signalP[:,1].reshape(-1), return_evmP)) 
       
        org.start()
        self.wait_process_done(org)
        EVMORG  = np.array(return_evmorg.get())
        org.join()
        return_evmorg._close() 
        org.terminate()
        del self.rf_signal
        
        wN.start()
        self.wait_process_done(wN)
        EVMN    = np.array(return_evmN.get())
        wN.join()
        return_evmN._close() 
        wN.terminate()
        del self.rf_signalN
        
        # TSP + DCErrFix=False generates rf_outP at Fc_predist (main() already
        # demodulates that path there). Sweep used tb.Fc for all three and
        # reported 100%+ post-reorder EVM.
        fc_p = self._rlsim_fc_ncrx()
        if fc_p is not None:
            self.print_log(
                type='I',
                msg='EVM(after Shuffle) using Fc_predist:{}'.format(fc_p))
        self._start_proc_with_fc(wPre, fc_p)
        self.wait_process_done(wPre)
        EVMP    = np.array(return_evmP.get())
        wPre.join()
        return_evmP._close() 
        wPre.terminate()
        del self.rf_signalP
        
        EVMORG= EVMORG[0][0]*100
        EVMN    = EVMN[0][0]*100
        EVMP    = EVMP[0][0]*100
        
        gc.collect()
        self.print_log(type="I", msg=f"EVM(Ideal):{np.round(EVMORG,2)}")
        self.print_log(type="I", msg=f"EVM(with dev.):{np.round(EVMN,2)}")
        self.print_log(type="I", msg=f"EVM(after Shuffle):{np.round(EVMP,2)}")
        
        EVM = np.vstack((EVMORG, EVMN, EVMP))

        return EVM

    def calcEVM_func(self, rf_signal, return_evm,  return_cnstl):
        self.print_log(type='I', msg='Receiver starting...')
        chip_receiver       = receiver(self)
        gen                 = NR_signal_generator(self)
        gen.seed            = self.noise_seed if self.meas_sim else 37 
        gen.norm            ='amp'
        gen.run_gen()

        chip_receiver.Fc     = -self.Fc
        chip_receiver.Rs_bb  = self.Rs_bb
        chip_receiver.Rs_sim = self.Rs_sim 
        chip_receiver.IOS.Members['sig_in'].Data=rf_signal
        chip_receiver.run()
        self.print_log(type='I', msg='Demodulating...')
        rx_data = chip_receiver.IOS.Members['out'].Data
        gen.IOS.Members['in_dem'].Data= chip_receiver.IOS.Members['out'].Data
        gen.run_dem()
        self.print_log(type='I', msg='...Done!')
        self.print_log(type='I', msg='Calculating_ EVM...')
        gen.run_EVM()
        EVM = gen.EVM
        constellation = gen.rxDataSymbols

        return_evm.put(EVM)
        return_cnstl.put(constellation)
        
        return rx_data

    def calcACLR_func(self, rf_signal, zoom_plt, return_aclr, return_X, return_Y):
        if zoom_plt:
            figX,figY,ACLR = plot_PSD.plot_PSD(signal=rf_signal,Fc=self.Fc,Fs=self.Rs_sim, double_sided=True, f_span= 5.5*self.BW, BW=self.BW, zoom_plt=1,legend=str(self.modulation)+", Ideal", PSD_min=-60, BW_conf=self.gen.BW_conf, ACLR_BW=self.gen.ACLR_BW, no_plot=1)
        else:
            figX,figY,ACLR = plot_PSD.plot_PSD(signal=rf_signal,Fc=self.Fc,Fs=self.Rs_sim, double_sided=True, f_span= 10e9, BW=self.BW, zoom_plt=1,legend=str(self.modulation)+", Ideal", PSD_min=-60, BW_conf=self.gen.BW_conf, ACLR_BW=self.gen.ACLR_BW, no_plot=1)

        #ACLR = (ACLR[1]+ ACLR[3])/2

        return_aclr.put(ACLR)
        return_X.put(figX)
        return_Y.put(figY)

    
    def calcACLRpar_func(self, rf_signal, return_aclr):
       _, _, ACLR   = plot_PSD.plot_PSD(signal=rf_signal ,Fc=self.Fc,Fs=self.Rs_sim, f_span= 5.5*self.BW, BW=self.BW,BW_conf=self.gen.BW_conf, ACLR_BW=self.gen.ACLR_BW, no_plot=1)
       #if self.BW== 50e6:
       #    ACLR    = (ACLR[0]+ACLR[-1])/2
       #else:
       ACLR    = (ACLR[1]+ACLR[3])/2
    
        
       return_aclr.put(ACLR)
    
    
    def calc_ACLRpar(self):
       
       return_aclrorg   = ctx.Manager().Queue() 
       return_aclrN     = ctx.Manager().Queue() 
       return_aclrP     = ctx.Manager().Queue() 
    
       org             = ctx.Process(target= self.calcACLRpar_func, args=(self.rf_signal[:,1].reshape(-1), return_aclrorg)) 
       wN              = ctx.Process(target= self.calcACLRpar_func, args=(self.rf_signalN[:,1].reshape(-1), return_aclrN)) 
       wPre            = ctx.Process(target= self.calcACLRpar_func, args=(self.rf_signalP[:,1].reshape(-1), return_aclrP)) 
       
       org.start()
       wN.start()
       fc_p = self._rlsim_fc_ncrx()
       if fc_p is not None:
           self.print_log(
               type='I',
               msg='ACLR(with shuffle) using Fc_predist:{}'.format(fc_p))
       self._start_proc_with_fc(wPre, fc_p)

       self.wait_process_done(org)
       self.wait_process_done(wN)
       self.wait_process_done(wPre)
       
       ACLRORG  = np.array(return_aclrorg.get())
       ACLRN    = np.array(return_aclrN.get())
       ACLRP    = np.array(return_aclrP.get())
       
       org.join()
       wN.join()
       wPre.join()

       return_aclrorg._close() 
       return_aclrN._close() 
       return_aclrP._close() 
       
       org.terminate()
       wN.terminate()
       wPre.terminate()
       #_, _, ACLRN   = plot_PSD.plot_PSD(signal=self.rf_signalN[:,1].reshape(-1),Fc=self.Fc,Fs=self.Rs_sim, f_span= 5.5*self.BW, BW=self.BW,BW_conf=self.gen.BW_conf, ACLR_BW=self.gen.ACLR_BW, no_plot=1)
       #ACLRN    = (ACLRN[1]+ACLRN[3])/2
       ##ACLRN    = np.mean(ACLRN)
       #gc.collect()
       #self.print_log(type='I', msg=f'PSD... before pre-distortion:{ACLRN} dB')
       #
       #_, _,ACLRP   = plot_PSD.plot_PSD(signal=self.rf_signalP[:,1].reshape(-1),Fc=self.Fc,Fs=self.Rs_sim, f_span= 5.5*self.BW, BW=self.BW,BW_conf=self.gen.BW_conf, ACLR_BW=self.gen.ACLR_BW, no_plot=1)
       #ACLRP    = (ACLRP[1]+ACLRP[3])/2
       ##ACLRP    = np.mean(ACLRP)
       #gc.collect()
       #self.print_log(type='I', msg=f'PSD... after pre-distortion:{ACLRP} dB')
       #
       #_,_,ACLRORG  = plot_PSD.plot_PSD(signal=self.rf_signal[:,1].reshape(-1),Fc=self.Fc,Fs=self.Rs_sim, f_span= 5.5*self.BW, BW=self.BW,BW_conf=self.gen.BW_conf, ACLR_BW=self.gen.ACLR_BW, no_plot=1)
       #ACLRORG= (ACLRORG[1]+ACLRORG[3])/2
       ##ACLRORG  = np.mean(ACLRORG)
       #gc.collect()
       #self.print_log(type='I', msg=f'PSD... for ideal:{ACLRORG} dB')
     
        
       #XORG,YORG,ACLRORG  = plot_PSD.plot_PSD(signal=self.rf_signal[:,1].reshape(-1),Fc=self.Fc,Fs=self.Rs_sim, f_span= 3e9, BW=self.BW,BW_conf=self.gen.BW_conf, ACLR_BW=self.gen.ACLR_BW, no_plot=1, double_sided=False, zoom_plt=1)
       
       self.print_log(type='I', msg=f'ACLR(ideal):{ACLRORG} dB')
       self.print_log(type='I', msg=f'ACLR(with dev.):{ACLRN} dB')
       self.print_log(type='I', msg=f'ACLR(with shuffle):{ACLRP} dB')

       ACLR = np.vstack((ACLRORG, ACLRN, ACLRP))

       X_axs= []#np.vstack((XORG, XN, XP))
       Y_axs= []#np.vstack((YORG, YN, YP))

       return ACLR, X_axs, Y_axs

    def _rlsim_fom_stack(self):
        """3-row FOM: nCrx / reintro / repair for rlsim metric files."""
        pm = self.chip_transmitter.phase_modulator

        def _one(name):
            val = getattr(pm, name, np.nan)
            arr = np.asarray(val, dtype=float).reshape(-1)
            if arr.size == 0:
                return np.nan
            return float(arr[0])

        return np.vstack((
            _one('fom_predist'),
            _one('fom_predist_reintro'),
            _one('fom_predist_reintro_repaired'),
        ))

    def _rlsim_fc_ncrx(self):
        """Carrier for nCrx RF/EVM/ACLR: Fc_predist after TSP, else self.Fc."""
        pm = self.chip_transmitter.phase_modulator
        fc_p = getattr(pm, 'Fc_predist', None)
        if fc_p is None:
            return None
        return fc_p

    def _rlsim_fc_reintro(self):
        pm = self.chip_transmitter.phase_modulator
        return getattr(pm, 'Fc_reintro_repaired', None)

    def _start_proc_with_fc(self, proc, fc):
        """Start a spawn Process after optionally swapping self.Fc."""
        if fc is None:
            proc.start()
            return proc
        fc_saved = self.Fc
        self.Fc = fc
        try:
            proc.start()
        finally:
            self.Fc = fc_saved
        return proc

    _SPAWN_PICKLE_SAFE_BYTES = 3 * (1 << 30)

    def _rf_spawn_pickle_unsafe(self, *arrays):
        limit = self._SPAWN_PICKLE_SAFE_BYTES
        for arr in arrays:
            if arr is None:
                continue
            try:
                if int(np.asarray(arr).nbytes) >= limit:
                    return True
            except Exception:
                continue
        return False

    def calc_ACLRpar_rlsim(self):
        """ACLR for nCrx / nCrx+reintro / repair (skip Ideal and pre-reorder)."""
        rf_ncrx = self.rf_signalP[:, 1].reshape(-1)
        rf_re = self.rf_signalP_reintro[:, 1].reshape(-1)
        rf_rp = self.rf_signalP_reintro_repaired[:, 1].reshape(-1)
        fc_ncrx = self._rlsim_fc_ncrx()
        fc_re = self._rlsim_fc_reintro()
        if self._rf_spawn_pickle_unsafe(rf_ncrx, rf_re, rf_rp):
            return self._calc_ACLRpar_rlsim_inproc(
                rf_ncrx, rf_re, rf_rp, fc_re, fc_ncrx=fc_ncrx)

        q_ncrx = ctx.Manager().Queue()
        q_re = ctx.Manager().Queue()
        q_rp = ctx.Manager().Queue()
        p_ncrx = ctx.Process(
            target=self.calcACLRpar_func, args=(rf_ncrx, q_ncrx))
        p_re = ctx.Process(
            target=self.calcACLRpar_func, args=(rf_re, q_re))
        p_rp = ctx.Process(
            target=self.calcACLRpar_func, args=(rf_rp, q_rp))
        self._start_proc_with_fc(p_ncrx, fc_ncrx)
        self._start_proc_with_fc(p_re, fc_re)
        self._start_proc_with_fc(p_rp, fc_re)
        self.wait_process_done(p_ncrx)
        self.wait_process_done(p_re)
        self.wait_process_done(p_rp)
        aclr_ncrx = np.array(q_ncrx.get())
        aclr_re = np.array(q_re.get())
        aclr_rp = np.array(q_rp.get())
        p_ncrx.join()
        p_re.join()
        p_rp.join()
        q_ncrx._close()
        q_re._close()
        q_rp._close()
        p_ncrx.terminate()
        p_re.terminate()
        p_rp.terminate()
        self.print_log(type='I', msg=f'ACLR(nCrx):{aclr_ncrx} dB')
        self.print_log(type='I', msg=f'ACLR(reintro):{aclr_re} dB')
        self.print_log(type='I', msg=f'ACLR(reintro+repair):{aclr_rp} dB')
        return np.vstack((aclr_ncrx, aclr_re, aclr_rp)), [], []

    def _calc_ACLRpar_rlsim_inproc(self, rf_ncrx, rf_re, rf_rp, fc_re,
                                  fc_ncrx=None):
        class _Q(object):
            def __init__(self):
                self._item = None

            def put(self, item):
                self._item = item

            def get(self):
                return self._item

        def _one(rf, fc=None):
            q = _Q()
            fc_saved = self.Fc
            if fc is not None:
                self.Fc = fc
            try:
                self.calcACLRpar_func(rf, q)
            finally:
                self.Fc = fc_saved
            return np.array(q.get())

        aclr_ncrx = _one(rf_ncrx, fc_ncrx)
        aclr_re = _one(rf_re, fc_re)
        aclr_rp = _one(rf_rp, fc_re)
        self.print_log(type='I', msg=f'ACLR(nCrx):{aclr_ncrx} dB')
        self.print_log(type='I', msg=f'ACLR(reintro):{aclr_re} dB')
        self.print_log(type='I', msg=f'ACLR(reintro+repair):{aclr_rp} dB')
        return np.vstack((aclr_ncrx, aclr_re, aclr_rp)), [], []

    def calc_EVMseq_rlsim(self):
        """EVM for nCrx / nCrx+reintro / repair (skip Ideal and pre-reorder)."""
        rf_ncrx = self.rf_signalP[:, 1].reshape(-1)
        rf_re = self.rf_signalP_reintro[:, 1].reshape(-1)
        rf_rp = self.rf_signalP_reintro_repaired[:, 1].reshape(-1)
        fc_ncrx = self._rlsim_fc_ncrx()
        fc_re = self._rlsim_fc_reintro()
        if self._rf_spawn_pickle_unsafe(rf_ncrx, rf_re, rf_rp):
            return self._calc_EVMseq_rlsim_inproc(
                rf_ncrx, rf_re, rf_rp, fc_re, fc_ncrx=fc_ncrx)

        q_ncrx = ctx.Manager().Queue()
        q_re = ctx.Manager().Queue()
        q_rp = ctx.Manager().Queue()
        p_ncrx = ctx.Process(
            target=self.calcEVMpar_func, args=(rf_ncrx, q_ncrx))
        p_re = ctx.Process(
            target=self.calcEVMpar_func, args=(rf_re, q_re))
        p_rp = ctx.Process(
            target=self.calcEVMpar_func, args=(rf_rp, q_rp))
        self._start_proc_with_fc(p_ncrx, fc_ncrx)
        self._start_proc_with_fc(p_re, fc_re)
        self._start_proc_with_fc(p_rp, fc_re)
        self.wait_process_done(p_ncrx)
        self.wait_process_done(p_re)
        self.wait_process_done(p_rp)
        evm_ncrx = np.array(q_ncrx.get())
        evm_re = np.array(q_re.get())
        evm_rp = np.array(q_rp.get())
        p_ncrx.join()
        p_re.join()
        p_rp.join()
        q_ncrx._close()
        q_re._close()
        q_rp._close()
        p_ncrx.terminate()
        p_re.terminate()
        p_rp.terminate()
        del self.rf_signalP
        del self.rf_signalP_reintro
        del self.rf_signalP_reintro_repaired
        gc.collect()
        evm_ncrx = evm_ncrx[0][0] * 100
        evm_re = evm_re[0][0] * 100
        evm_rp = evm_rp[0][0] * 100
        self.print_log(type='I', msg=f'EVM(nCrx):{np.round(evm_ncrx, 2)}')
        self.print_log(type='I', msg=f'EVM(reintro):{np.round(evm_re, 2)}')
        self.print_log(
            type='I', msg=f'EVM(reintro+repair):{np.round(evm_rp, 2)}')
        return np.vstack((evm_ncrx, evm_re, evm_rp))

    def _calc_EVMseq_rlsim_inproc(self, rf_ncrx, rf_re, rf_rp, fc_re,
                                 fc_ncrx=None):
        class _Q(object):
            def __init__(self):
                self._item = None

            def put(self, item):
                self._item = item

            def get(self):
                return self._item

        def _one(rf, fc=None):
            q = _Q()
            fc_saved = self.Fc
            if fc is not None:
                self.Fc = fc
            try:
                self.calcEVMpar_func(rf, q)
            finally:
                self.Fc = fc_saved
            return np.array(q.get())

        evm_ncrx = _one(rf_ncrx, fc_ncrx)
        del self.rf_signalP
        evm_re = _one(rf_re, fc_re)
        del self.rf_signalP_reintro
        evm_rp = _one(rf_rp, fc_re)
        del self.rf_signalP_reintro_repaired
        gc.collect()
        evm_ncrx = evm_ncrx[0][0] * 100
        evm_re = evm_re[0][0] * 100
        evm_rp = evm_rp[0][0] * 100
        self.print_log(type='I', msg=f'EVM(nCrx):{np.round(evm_ncrx, 2)}')
        self.print_log(type='I', msg=f'EVM(reintro):{np.round(evm_re, 2)}')
        self.print_log(
            type='I', msg=f'EVM(reintro+repair):{np.round(evm_rp, 2)}')
        return np.vstack((evm_ncrx, evm_re, evm_rp))

    def wait_process_done(self, proc, wait_time=1):
        # Monitor the status of another process 
        if not proc.is_alive():
            time.sleep(wait_time)


    def plot_old_model(self):
        #pdb.set_trace()
        if self.new_model==False and self.plot_time == True:
            self.print_log(type='I', msg='Doing time plots for the old model')
            n_samples = 100#*self.Rs_rf_multiplier 
            timePlot(signal =  self.chip_transmitter.phase_sig1, Fs = self.Rs_sim, legend= " OLD Phase_modulator signal1 out",samples = n_samples) 
            timePlot(signal = self.chip_transmitter.phase_sig2, Fs = self.Rs_sim, legend= "OLD Phase_modulator signal2 out",samples = n_samples) 
            timePlot(signal = self.chip_transmitter.s[:,1], Fs = self.Rs_sim, legend= "OLD PA signal out", samples=n_samples) 

            #timePlot (signal = self.chip_transmitter.s_interpolator[:,1], Fs = self.Rs_rf, legend = "OLD Interpolator Out real" )  
            #timePlot (signal = self.chip_transmitter.s_interpolator[:,2], Fs = self.Rs_rf, legend = "OLD Interpolator Out imag" )  
            #
            #timePlot (signal = self.chip_transmitter.phi1, Fs = self.Rs_rf, legend = "OLD Converter out (phi1)" )  
            #timePlot (signal = self.chip_transmitter.phi2 , Fs = self.Rs_rf, legend = "OLD Converter out (phi2)" )  
            #timePlot (signal = self.chip_transmitter.amplitude_out , Fs = self.Rs_rf, legend = "OLD Converter out (Amp)" )  

            #timePlot (signal = self.chip_transmitter.phase_sig1, Fs = self.Rs_sim, legend = "OLD Phase Modulator out" )  
            #timePlot (signal = self.chip_transmitter.phase_sig2, Fs = self.Rs_sim, legend = "OLD Phase Modulator out" ) 

            #timePlot (signal =self.chip_transmitter.s[:,1] , Fs = self.Rs_sim, legend = "OLD Power Amplifier out" )  

        if self.new_model == False and self.plot_freq == True:
            plot_PSD.plot_PSD(signal= self.chip_transmitter.phase_sig1, Fc=self.Fc , Fs= self.Rs_sim, double_sided = False, f_span=2*self.BW, legend = "Phase Modulator  out1", zoom_plt=1)
            plot_PSD.plot_PSD(signal= self.chip_transmitter.phase_sig2, Fc=self.Fc , Fs= self.Rs_sim, double_sided = False, f_span=2*self.BW, legend = "Phase Modulator  out2", zoom_plt=1)
            plot_PSD.plot_PSD(signal= self.chip_transmitter.s[:,1], Fc=self.Fc , Fs= self.Rs_sim, double_sided = False, f_span=2*self.BW, legend = "Power Amplifier out", zoom_plt=1)

            
            #plot_PSD.plot_PSD(signal= self.chip_transmitter.s_interpolator[:,1], Fc= 0, Fs= self.Rs_rf, double_sided = False, legend = "OLD Interpolator Out real")
            #plot_PSD.plot_PSD(signal= self.chip_transmitter.s_interpolator[:,2], Fc= 0, Fs= self.Rs_rf, double_sided = False, legend = "OLD Interpolator Out imag")
            #
            #plot_PSD.plot_PSD(signal= self.chip_transmitter.phi1, Fc= 0, Fs= self.Rs_rf, double_sided = False, legend = "OLD Converter out (phi1)")
            #plot_PSD.plot_PSD(signal= self.chip_transmitter.phi2, Fc= 0, Fs= self.Rs_rf, double_sided = False, legend = "OLD Converter out (phi2)")
            #plot_PSD.plot_PSD(signal= self.chip_transmitter.amplitude_out, Fc= 0, Fs= self.Rs_rf, double_sided = False, legend = "OLD Converter out (Amp)")
            #
            #plot_PSD.plot_PSD(signal= self.chip_transmitter.phase_sig1, Fc= self.Fc, Fs= self.Rs_sim, double_sided = True, legend = "OLD Phase Modulator out")
            #plot_PSD.plot_PSD(signal= self.chip_transmitter.phase_sig2, Fc= self.Fc, Fs= self.Rs_sim, double_sided = True, legend = "OLD Phase Modulator out")
            #
            #plot_PSD.plot_PSD(signal= self.chip_transmitter.s[:,1], Fc= self.Fc, Fs= self.Rs_sim, double_sided = True, legend = "OLD Power Amplifier out")
            

    def plot_new_model(self):
        #pdb.set_trace()
        if self.new_model == True and self.plot_time == True:
            n_samples = 100*self.Rs_rf_multiplier 
            timePlot(signal = self.phase_mod_sig1, Fs = self.Rs_sim, legend= "Phase_modulator signal1 out",samples = n_samples) 
            timePlot(signal = self.phase_mod_sig2, Fs = self.Rs_sim, legend= "Phase_modulator signal2 out",samples = n_samples) 
            timePlot(signal = self.power_amp_sig, Fs = self.Rs_sim, legend= "PA signal out", samples=n_samples) 

        if self.new_model==True and self.plot_freq == True:
            self.print_log(type='I', msg='Doing freq plots/PSD')
            #pdb.set_trace()
            plot_PSD.plot_PSD(signal= self.chip_transmitter.scs.interpolator.test1.reshape(-1) , Fc= 0, Fs= self.Rs_rf, double_sided = False, legend = "Interpolator Out real", PSD_min = -100)
            #plot_PSD.plot_PSD(signal= interpolator_sig.imag, Fc= 0, Fs= self.Rs_rf, double_sided = False, legend = "Interpolator Out imag")
            
            #plot_PSD.plot_PSD(signal= converter_sig0, Fc= 0, Fs= self.Rs_rf, double_sided = False, legend = "Converter out (phi1)")
            #plot_PSD.plot_PSD(signal= converter_sig1, Fc= 0, Fs= self.Rs_rf, double_sided = False, legend = "Converter out (phi2)")
            #plot_PSD.plot_PSD(signal= converter_sig2, Fc= 0, Fs= self.Rs_rf, double_sided = False, legend = "Converter out (Amp)")
            
            #plot_PSD.plot_PSD(signal= phase_mod_sig1, Fc= 0, Fs= self.Rs_sim, double_sided = True, legend = "Phase Modulator out")
            #plot_PSD.plot_PSD(signal= phase_mod_sig2, Fc= 0, Fs= self.Rs_sim, double_sided = True, legend = "Phase Modulator out")
            #plot_PSD.plot_PSD(signal= phase_mod_sig1, Fc= self.Fc, Fs= self.Rs_sim, double_sided = True, legend = "Phase Modulator out")
            #plot_PSD.plot_PSD(signal= phase_mod_sig2, Fc= self.Fc, Fs= self.Rs_sim, double_sided = True, legend = "Phase Modulator out")
            
            #plot_PSD.plot_PSD(signal= power_amp_sig, Fc= self.Fc, Fs= self.Rs_sim, double_sided = True, legend = "Power Amplifier out")
            #plot_PSD.plot_PSD(signal= power_amp_sig, Fc= 0, Fs= self.Rs_sim, double_sided = True, legend = "Power Amplifier out")
           

            plot_PSD.plot_PSD(signal= self.chip_transmitter.scs.IOS.Members['scs_bb_data_in'].Data.reshape(-1), Fc=0 , Fs= self.Rs_bb, double_sided = True, f_span=15*self.BW, legend = "BB data in SCS", zoom_plt=0)
          
            #plot_PSD.plot_PSD(signal= self.chip_transmitter.scs.interpolator.IOS.Members['interpolator_I_out'].Data.reshape(-1), Fc=0 , Fs= self.Rs_rf, double_sided = True, f_span=15*self.BW, legend = "Interpolator I out", zoom_plt=0)
            #plot_PSD.plot_PSD(signal= self.chip_transmitter.scs.interpolator.IOS.Members['interpolator_Q_out'].Data.reshape(-1), Fc=0 , Fs= self.Rs_rf, double_sided = True, f_span=15*self.BW, legend = "Interpolator Q out", zoom_plt=0)

            #plot_PSD.plot_PSD(signal= self.chip_transmitter.scs.converter.IOS.Members['insig'].Data.real.reshape(-1), Fc=0 , Fs= self.Rs_rf, double_sided = True, f_span=15*self.BW, legend = "SCS I in", zoom_plt=0)
            #plot_PSD.plot_PSD(signal= self.chip_transmitter.scs.converter.IOS.Members['insig'].Data.imag.reshape(-1), Fc=0 , Fs= self.Rs_rf, double_sided = True, f_span=15*self.BW, legend = "SCS Q in", zoom_plt=0)

            #plot_PSD.plot_PSD(signal= self.chip_transmitter.scs.converter.IOS.Members['sig_out'].Data[:,0].reshape(-1), Fc=0 , Fs= self.Rs_rf, double_sided = True, f_span=15*self.BW, legend = "Converter out 1", zoom_plt=0)
            #plot_PSD.plot_PSD(signal= self.chip_transmitter.scs.converter.IOS.Members['sig_out'].Data[:,1].reshape(-1), Fc=0 , Fs= self.Rs_rf, double_sided = True, f_span=15*self.BW, legend = "Converter out 2", zoom_plt=0)
            #plot_PSD.plot_PSD(signal= self.chip_transmitter.scs.converter.IOS.Members['sig_out'].Data[:,2].reshape(-1), Fc=0 , Fs= self.Rs_rf, double_sided = True, f_span=15*self.BW, legend = "Converter out 3", zoom_plt=0)

            #plot_PSD.plot_PSD(signal= self.chip_transmitter.phase_modulator.phi1, Fc=0 , Fs= self.Rs_rf, double_sided = True, f_span=15*self.BW, legend = "Phase Modulator phase in 1", zoom_plt=0)
            #plot_PSD.plot_PSD(signal= self.chip_transmitter.phase_modulator.phi2, Fc=0 , Fs= self.Rs_rf, double_sided = True, f_span=15*self.BW, legend = "Phase Modulator phase in 2", zoom_plt=0)

            #


            #plot_PSD.plot_PSD(signal= self.chip_transmitter.scs.IOS.Members['scs_data_out'].Data[:,0].reshape(-1), Fc=0 , Fs= self.Rs_rf, double_sided = True, f_span=15*self.BW, legend = "SCS out 1", zoom_plt=0)
            #plot_PSD.plot_PSD(signal= self.chip_transmitter.scs.IOS.Members['scs_data_out'].Data[:,1].reshape(-1), Fc=0 , Fs= self.Rs_rf, double_sided = True, f_span=15*self.BW, legend = "SCS out 2", zoom_plt=0)
            #plot_PSD.plot_PSD(signal= self.chip_transmitter.scs.IOS.Members['scs_data_out'].Data[:,2].reshape(-1), Fc=0 , Fs= self.Rs_rf, double_sided = True, f_span=15*self.BW, legend = "SCS out 3", zoom_plt=0)


            #plot_PSD.plot_PSD(signal= self.chip_transmitter.phase_modulator.phi1_oversampled, Fc=0 , Fs= self.Rs_sim, double_sided = True, f_span=15*self.BW, legend = "Phase Modulator phase sim 1", zoom_plt=0)
            #plot_PSD.plot_PSD(signal= self.chip_transmitter.phase_modulator.phi2_oversampled, Fc=0 , Fs= self.Rs_sim, double_sided = True, f_span=15*self.BW, legend = "Phase Modulator phase sim 2", zoom_plt=0)

            #plot_PSD.plot_PSD(signal= self.phase_mod_sig1, Fc=self.Fc , Fs= self.Rs_sim, double_sided = False, f_span=2*self.BW, legend = "Phase Modulator  out1", zoom_plt=1)
            #plot_PSD.plot_PSD(signal= self.phase_mod_sig2, Fc=self.Fc , Fs= self.Rs_sim, double_sided = False, f_span=2*self.BW, legend = "Phase Modulator  out2", zoom_plt=1)
            #plot_PSD.plot_PSD(signal= self.power_amp_sig, Fc=self.Fc , Fs= self.Rs_sim, double_sided = False, f_span=2*self.BW, legend = "Power Amplifier out", zoom_plt=1)


def freqPlot(**kwargs):

    if 'signal' in kwargs:
        insig = kwargs.get('signal', "[]")
    if 'Fs' in kwargs:
        Fs = kwargs.get('Fs')
    hold_on = kwargs.get('hold_on', False)
    if 'legend' in kwargs:
        legend = kwargs.get('legend')


    n = len(insig)
    k = arange(n)

    T = n/Fs
    freq = (k/T)
    freq = freq[range(int(n/2))]

    Y = scpy_fft.fft(insig,n, workers= os.cpu_count() )/n
    
    Y = Y[range(int(n/2))]
    Y_max = np.max(pow(np.abs(Y),2))
    Y = 10 * np.log10(pow(abs(Y),2)/abs(Y_max))
    #print(Y)

    plt.plot(freq, Y, label = str(legend))
    plt.ylim(-100,10)
    plt.title("Frequency spectrum")
    plt.xlabel('Fequency (Hz)')
    plt.ylabel('Gain (dB)')
    plt.legend(loc = 'upper right')
    if hold_on == False:
        fig = plt.figure()
        plt.show(block= False)
        return fig


def timePlot(**kwargs):

    if 'signal' in kwargs:
        insig = kwargs.get('signal', [])
    if 'Fs' in kwargs:
        Fs = kwargs.get('Fs')
    hold_on = kwargs.get('hold_on', False)
    if 'legend' in kwargs:
        legend = kwargs.get('legend')

    samples = kwargs.get('samples',len(insig)-1)


    n = len(insig)
    Ts = 1/Fs
    T_sig = n * Ts

    t = np.arange(0,T_sig, Ts)
    fig = plt.figure()
    plt.plot(t[0:samples], insig[0:samples], label = str(legend))
    plt.title("Time domain plot")
    plt.xlabel('Time (s)')
    plt.ylabel('Magnitude')
    plt.legend(loc = 'upper right')
    if hold_on == False:
        
        plt.show(block= False)
        return fig


def write_to_file(**kwargs):

    if 'dir' in kwargs:
        dir = kwargs.get('dir', os.getcwd())+"/../"
    if 'f_name' in kwargs:
        f_name = kwargs.get('f_name', "sim")

    data = kwargs.get('f_data', "[]")

    if not os.path.exists(dir+str(f_name)):
        os.mkdir(dir+str(f_name))
    else:
        print("Directory", dir+str(f_name), "already exists")

    path = dir +str(f_name) + "/"

    with open(path + str(f_name)+ '.csv', 'w') as f:
        writer = csv.writer(f)
        writer.writerow(data)
  


if __name__=="__main__":
    import matplotlib.pyplot as plt
    from  ht_testbench import *
    from  ht_testbench.controller import controller as ht_testbench_controller
    import pdb

    # Testbench initialization
    test=ht_testbench()
    test.new_model = True
    test.modulation = 'multi_outphasing'
    # Set testbench parameters here for some basic test
    # You may write additional simulation sctipts to other files
    # or provide control for paramaters through invogation parameters.
    test.BWP=np.array([[[3,7,0,1]]])
    test.QAM="64QAM"
    test.loop = False
    test.init()

    # Then run it
    test.run()
    test.calc_EVM()
    input("Press to exit the run")



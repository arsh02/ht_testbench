"""
=================================
Hattrick Testbench (ht_testbench)
=================================

Cartesian-only testbench of the Hattrick transmitter (hw_hack subset).

Chain: NR_signal_generator -> ht_chip (scs + I/Q up-conversion) -> receiver -> demod -> EVM.
ACLR comes from the PSD of the RF output.

Initially written by Marko Kosunen, marko.kosunen@aalto.fi, 2017.
"""

import os
import sys
if not (os.path.abspath('../../thesdk') in sys.path):
    sys.path.append(os.path.abspath('../../thesdk'))

import numpy as np

from thesdk import *
from rtl import *
from spice import *
from NR_signal_generator import *
from ht_chip import *
from receiver import *
import plot_PSD as plot_PSD
import plot_format

plot_format.set_style('isscc')


class ht_testbench(thesdk):
    @property
    def _classfile(self):
        return os.path.dirname(os.path.realpath(__file__)) + "/" + __name__

    def __init__(self, *arg):
        """ Attributes
        ----------
        BW : array of float
            Bandwidth of each carrier.
        BWP : array
            Bandwidth part of each carrier, [numerology, symbols, f_low, f_high].
        QAM : str
            Modulation of the generated signal (4QAM, 16QAM, 64QAM, 256QAM).
        Fc : float
            Carrier frequency in Hz.
        Rs_rf : float
            Sampling rate at the interpolator output.
        Rs_rf_multiplier : int
            Oversampling between Rs_rf and the RF simulation rate Rs_sim.
        modulation : str
            Must be 'cartesian'.
        """
        self.print_log(type='I', msg='Inititalizing %s' % (__name__))
        self.proplist = ['Rs', 'BW', 'BWP', 'QAM', 'interp_factor', 'new_model',
                         'Rs_rf_multiplier', 'phase_br2inv', 'Rs_rf', 'am_resolution']

        self.Rs = 100e6
        self.IOS = Bundle()
        self.model = 'py'
        self.par = False
        self.queue = []

        self.BWP = np.array([[[3, 4, 0, 1]]])
        self.QAM = "64QAM"
        self.osr = 1
        self.Fc = 13 * 10**9
        self.BW = np.array([200e6])
        self.interp_factor = int(2**4 * (200e6 / self.BW[0]))

        self.Rs_bb = 0
        self.Rs_rf = 4e9
        self.Rs_sim = 0
        self.in_bits = np.array([["max"]])

        self.EVM = 0
        self.ACLR = 0
        self.am_resolution = 10
        self.modulation = 'cartesian'
        self.phase_br2inv = False
        self.Rs_rf_multiplier = 2**5
        self.new_model = True

        if len(arg) >= 1:
            parent = arg[0]
            self.copy_propval(parent, self.proplist)
            self.parent = parent

    def init(self):
        """Create the generator, the transmitter chip and the receiver, and connect them."""
        self.gen = NR_signal_generator(self)
        self.gen.norm = 'amp'
        self.chip_transmitter = ht_chip(self)
        self.chip_transmitter.new_model = self.new_model
        self.chip_receiver = receiver(self)

        self.gen.IOS.Members['out'] = self.chip_transmitter.IOS.Members['bb_data_in']
        self.chip_receiver.IOS.Members['sig_in'] = self.chip_transmitter.IOS.Members['rf_out']
        self.gen.IOS.Members['in_dem'] = self.chip_receiver.IOS.Members['out']

    def main(self):
        """Generate the NR signal and run the transmitter."""
        self.gen.seed = 37
        self.gen.run_gen()

        self.Rs_bb = self.gen.s_struct['Fs']
        self.chip_transmitter.Rs_bb = self.Rs_bb
        self.chip_transmitter.interp_factor = self.Rs_rf / self.Rs_bb
        self.interp_factor = self.chip_transmitter.interp_factor
        self.chip_transmitter.Fc = self.Fc
        self.chip_transmitter.run()

        self.Rs_rf = self.chip_transmitter.Rs_rf
        self.Rs_sim = self.chip_transmitter.Rs_sim
        self.rf_signal = self.chip_transmitter.IOS.Members['rf_out'].Data.reshape(-1)

    def run(self, *arg):
        if len(arg) > 0:
            self.par = True
            self.queue = arg[0]
        if self.model == 'py':
            self.main()

    def calc_aclr(self, **kwargs):
        """Return (freq_axis, psd_dB, ACLR) of the RF output.

        ACLR is the mean of the lower and upper adjacent channel values in dB.
        """
        x, y, aclr = plot_PSD.plot_PSD(
            signal=self.rf_signal, Fc=self.Fc, Fs=self.Rs_sim,
            double_sided=True, f_span=5.5 * self.BW, BW=self.BW, zoom_plt=1,
            legend=str(self.modulation), PSD_min=-60,
            BW_conf=self.gen.BW_conf, ACLR_BW=self.gen.ACLR_BW, no_plot=1)
        self.ACLR = (aclr[1] + aclr[3]) / 2
        return x, y, self.ACLR

    def calc_evm(self):
        """Run the receiver, demodulate and return (EVM in %, rx symbols, ideal symbols)."""
        self.chip_receiver.Fc = -self.Fc
        self.chip_receiver.Rs_bb = self.Rs_bb
        self.chip_receiver.Rs_sim = self.Rs_sim
        self.chip_receiver.IOS.Members['sig_in'].Data = self.rf_signal
        self.chip_receiver.run()
        self.print_log(type='I', msg='Demodulating...')
        self.gen.run_dem()
        self.print_log(type='I', msg='Calculating EVM...')
        self.gen.run_EVM()
        self.EVM = self.gen.EVM[0][0] * 100
        return self.EVM, self.gen.rxDataSymbols[0][0], self.gen.cnstl[0][0]

add wave -position insertpoint  \
sim/:tb_ht_testbench:A \
sim/:tb_ht_testbench:initdone \
sim/:tb_ht_testbench:clock \
sim/:tb_ht_testbench:Z \

run -all

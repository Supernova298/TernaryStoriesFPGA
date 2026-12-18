SIM ?= nvc
TOPLEVEL_LANG = vhdl
VHDL_SOURCES = $(PWD)/../rtl/adder.vhd
COCOTB_TOPLEVEL = adder
COCOTB_TEST_MODULES = test_adder
EXTRA_ARGS += --std=2008
include $(shell cocotb-config --makefiles)/Makefile.sim


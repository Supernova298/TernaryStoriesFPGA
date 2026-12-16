import cocotb
import random
from cocotb.triggers import ValueChange, Timer
@cocotb.test
async def test_one_thousand(dut):
	for i in range (1000):
		randomA = random.randint(-128, 127)
		randomB = random.randint(-128, 127)
		dut.A.value = randomA
		dut.B.value = randomB
		await Timer(1, unit = "ns")
		real = dut.Y.value.to_signed()
		assert real == randomA + randomB, f"{randomA} + {randomB}: expected {randomA+randomB}, got {real}"
	dut.A.value = -128
	dut.B.value = -128
	await Timer(1, unit = "ns")
	real = dut.Y.value.to_signed()
	assert real == -128 + -128, f"-128 + -128: expected {-128+(-128)}, got {real}" 
	dut.A.value = 127
	dut.B.value = 127
	await Timer(1, unit = "ns")
	real = dut.Y.value.to_signed()
	assert real == 127 + 127, f"127 + 127: expected {127+127}, got {real}"
	dut.A.value = 127
	dut.B.value = -128
	await Timer(1, unit = "ns")
	real = dut.Y.value.to_signed()
	assert real == 127 + -128, f"127 + -128: expected {127+(-128)}, got {real}"
	dut.A.value = 0
	dut.B.value = 0
	await Timer(1, unit = "ns")
	real = dut.Y.value.to_signed()
	assert real == 0, f"0 + 0: expected {randomA+randomB}, got {real}"
	dut.A.value = -1
	dut.B.value = -1
	await Timer(1, unit = "ns")
	real = dut.Y.value.to_signed()
	assert real == -1 + -1, f"-1 + -1: expected {-1+-1}, got {real}"

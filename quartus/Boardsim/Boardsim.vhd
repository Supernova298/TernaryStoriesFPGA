library ieee;
use ieee.std_logic_1164.all;

entity test is port (
	A : in std_logic;
	B : out std_logic
);
end test;
architecture behavioral of test is
begin
	B <= not(A);
end behavioral;
library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
entity adder is port(
	A, B:	in	signed(7 downto 0);
	Y: 	out	signed(8 downto 0));
end adder;

architecture behavior of adder is
begin
	Y <= resize(A, 9) + resize(B, 9);

end behavior;

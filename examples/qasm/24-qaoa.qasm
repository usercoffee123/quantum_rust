OPENQASM 3.0;
include "stdgates.inc";
qubit[24] q;

// Two rounds of MaxCut QAOA on a cycle. CX-RZ-CX implements RZZ.
h q;
cx q[0:2:22], q[1:2:23];
rz(-0.64) q[1:2:23];
cx q[0:2:22], q[1:2:23];
cx q[1:2:21], q[2:2:22];
rz(-0.64) q[2:2:22];
cx q[1:2:21], q[2:2:22];
cx q[23], q[0];
rz(-0.64) q[0];
cx q[23], q[0];
rx(0.52) q;
cx q[0:2:22], q[1:2:23];
rz(-0.39) q[1:2:23];
cx q[0:2:22], q[1:2:23];
cx q[1:2:21], q[2:2:22];
rz(-0.39) q[2:2:22];
cx q[1:2:21], q[2:2:22];
cx q[23], q[0];
rz(-0.39) q[0];
cx q[23], q[0];
rx(0.81) q;

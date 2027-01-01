OPENQASM 3.0;
include "stdgates.inc";
qubit[22] q;

// Two rounds of MaxCut QAOA on a cycle. CX-RZ-CX implements RZZ.
h q;
cx q[0:2:20], q[1:2:21];
rz(-0.64) q[1:2:21];
cx q[0:2:20], q[1:2:21];
cx q[1:2:19], q[2:2:20];
rz(-0.64) q[2:2:20];
cx q[1:2:19], q[2:2:20];
cx q[21], q[0];
rz(-0.64) q[0];
cx q[21], q[0];
rx(0.52) q;
cx q[0:2:20], q[1:2:21];
rz(-0.39) q[1:2:21];
cx q[0:2:20], q[1:2:21];
cx q[1:2:19], q[2:2:20];
rz(-0.39) q[2:2:20];
cx q[1:2:19], q[2:2:20];
cx q[21], q[0];
rz(-0.39) q[0];
cx q[21], q[0];
rx(0.81) q;

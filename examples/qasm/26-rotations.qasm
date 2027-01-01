OPENQASM 3.0;
include "stdgates.inc";
qubit[26] q;

// Four layers of rotations and alternating nearest-neighbor CX gates.
ry(0.41) q;
rz(-0.17) q;
cx q[0:2:24], q[1:2:25];
ry(-0.29) q;
rz(0.73) q;
cx q[1:2:23], q[2:2:24];
ry(1.13) q;
rz(0.31) q;
cx q[0:2:24], q[1:2:25];
ry(-0.56) q;
rz(-0.43) q;
cx q[1:2:23], q[2:2:24];

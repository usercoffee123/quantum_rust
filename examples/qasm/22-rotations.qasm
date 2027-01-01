OPENQASM 3.0;
include "stdgates.inc";
qubit[22] q;

// Four layers of rotations and alternating nearest-neighbor CX gates.
ry(0.41) q;
rz(-0.17) q;
cx q[0:2:20], q[1:2:21];
ry(-0.29) q;
rz(0.73) q;
cx q[1:2:19], q[2:2:20];
ry(1.13) q;
rz(0.31) q;
cx q[0:2:20], q[1:2:21];
ry(-0.56) q;
rz(-0.43) q;
cx q[1:2:19], q[2:2:20];

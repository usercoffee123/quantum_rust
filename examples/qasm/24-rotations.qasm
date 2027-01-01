OPENQASM 3.0;
include "stdgates.inc";
qubit[24] q;

// Four layers of rotations and alternating nearest-neighbor CX gates.
ry(0.41) q;
rz(-0.17) q;
cx q[0:2:22], q[1:2:23];
ry(-0.29) q;
rz(0.73) q;
cx q[1:2:21], q[2:2:22];
ry(1.13) q;
rz(0.31) q;
cx q[0:2:22], q[1:2:23];
ry(-0.56) q;
rz(-0.43) q;
cx q[1:2:21], q[2:2:22];

These are the scripts I prompted claude to write up. 
I am still going through the code.


The main issue I found was that in order to train the pinn it would need to differentiate through orbitzoo.
I left orbitzoo as some function

x_next = orbitzoo(x, u, dt)

^^ I think the PINN would have to differentiate through this, so the two solutions I found from claude was

1) approximate orbitzoo with a simpler x' = Ax + Bu and differentiate through that
2) use a gradient free optimization

The template I was telling to make is something like the following


State x = = [x,y,z,vx,vy,vz]
thrust u is [ux, ut, uz]

our controller is
 u(x) = u_max * tanh((u_LQR(x) + pi0(x)) / u_max)

our trained pi0(x) output

pi0(x) = pi_max * tanh((net(x) - net(0)) / pi_max
pi_max is a large number to map the [-1,1] output to [-pi_max, pi_max]

net(x) is the actual PINN we train
net(x) - net(0) ensures that pi0(x) = 0 when x = 0

I can fill in more but it was so that

outer loop -> updates pi0(x) model
inner loop -> updates W ( a function that is closer to 0 near the refrence trajectory and closer to 1 at the edge of DOA)

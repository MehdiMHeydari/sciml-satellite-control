These are the scripts I prompted claude to write up, but I'm still going through the code.


The main thing I found was that in order to train the pinn it would need to differentiate through orbitzoo.

I left orbitzoo as a black box function

x_next = orbitzoo(x, u, dt)

^^ I think the PINN would have to differentiate through this, so the two solutions I think are

1) approximate orbitzoo with a simpler x' = Ax + Bu and differentiate through that (in zubov_surrogate.py)
2) use a gradient free optimization (in zubox_es.py)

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
inner loop -> updates W(x) ( a function that is closer 0 near the refrence trajectory and closer to 1 at the edge of DOA)





COMPUTATION GRAPH



x_0 -> u_0 -> x_1 -> u_1 -> x_2 -> u_2 -> ... -> x_79 -> u_79 -> x_80

1) we go from  x_i -> u_i using 

u_i = LQR(x_i) + pi0(x_i)

the code smooth clamps the result between [-u_max, u_max] where pi_max is some large number

u_i = u_max * tanh( (LQR(x_i) + pi0(x_i)) / u_max)


pi0(x_i) itself is

pi(x_i) = net(x_i) - net(0)  so we get pi(0) = 0, where net(x) is a neural network

the code also smooth clamps this between [-pi_max, pi_max]

pi0(x_i) = net(x_i) - net(0) 
pi0(x_i) = pi_max * tanh( (net(x_i) - net(0)) / pi_max)



2) I think we go from u_i -> x_i using

x_{i+1} = orbitzoo(x_i, u_i, dt)

or we use a surrogate model

method of computing dervative x_dot = surrogate(x_i, u_i)

x_{i+1} = RK4(method of computing derivative x_dot, x_i, u_i, dt)




3) 
fuel += ||u_i|| dt and 
acc += ||x_i|| dt



4)
Loss = w_acc * acc.mean() + w_fuel * fuel.mean() + w_vol * vol(DOA)


5) 
Outline

Fit Surrogate Model
Find W

for i in range(200):
    pick x_0 uniformly at random in [-1,1] in a batch of 256
    rollout x_0 -> u_0 -> x_1 -> u_1 -> x_2 -> u_2 -> ... -> x_79 -> u_79 -> x_80 for each x_0 in the batch of 256
    calculate average fuel and acc
    calculate volume of DOA
    loss = w_acc * acc.mean() + w_fuel * fuel.mean() + w_vol * vol(DOA)
    backpropogate to update parameters of pi0

    every 50 iterations -> fit new surrogate model
    every 10 iterations -> fit new W (black box right now)



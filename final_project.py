import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as patches


#define constants
grv = 9.81 #gravity in m/s^2
k = 250 #spring constant in N/m
m = 35 #mass in kg
r = 1.5 #radius in m
b = 2 #damping coefficient in Ns/m


def part_a(grv, k, m, r, b):
    #initial conditions
    y0 = 10 #initial height in m
    v0 = 0 #initial velocity in m/s
    dt = 0.01 #time step in seconds
    tf = 15.0 #final time in seconds
    t = np.arange(0,tf,dt)

    u=0 #propulsion force in N

    y = y0
    ydot = v0
    yddot = 0
    Felastic = 0


    Fgravity = m*grv
    Fdamping = -b*np.linalg.norm(ydot)*ydot
    Fpropulsion = u

    Sf= Fpropulsion - Fgravity + Felastic + Fdamping

    v_log = np.array([])
    y_log = np.array([])
    t_log = np.array([])

    #simulation loop
    for i in range (len(t)):
        #update acceleration
        yddot = Sf/m
        
        #update velocity
        ydot = ydot + yddot*dt
        
        #update position
        y = y + ydot*dt

        #calculate forces
        #elastic force only acts when y<r (contact with ground)   
        if y<r: 
            Felastic = k*(r-y)
        else:
            Felastic = 0

        if y <= 0: #prevent going below ground
            k_wall = 100000  #huge stiffness for concrete
            F_wall = k_wall * (0 - y) # push back hard
            Felastic = -Felastic + F_wall
        
        #force calulations
        Fgravity = m*grv
        Fdamping = -b*np.linalg.norm(ydot)*ydot
        Fpropulsion = u
        #net force
        Sf= Fpropulsion - Fgravity + Felastic + Fdamping

        #log data for plotting
        v_log = np.append(v_log, ydot)
        y_log = np.append(y_log, y)
        t_log = np.append(t_log, t)

        #print status every 3 seconds
        if i % 300 == 0:
            print(f"Time: {i*dt:.2f} s, Height: {y:.2f} m, Velocity: {ydot:.2f} m/s")

    plt.figure(figsize=(10, 8))

    #plot position
    plt.subplot(3, 1, 1)
    plt.plot(t, y_log, label='Height (y)')
    plt.ylabel('Height (m)')
    plt.legend()
    plt.grid(True)

    #plot velocity
    plt.subplot(3, 1, 2)
    plt.plot(t, v_log, color='orange', label='Velocity (v)')
    plt.ylabel('Velocity (m/s)')
    plt.grid(True)

    #plot phase portrait
    plt.subplot(3, 1, 3)
    plt.plot(y_log, v_log, color='green')
    plt.xlabel('Height (m)')
    plt.ylabel('Velocity (m/s)')
    plt.title('Phase Portrait')
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    #animation setup
    fig, ax = plt.subplots(figsize=(6, 8))

    #setup Plot
    ax.set_xlim(-5, 5)
    ax.set_ylim(0, 12)  
    ax.set_aspect('equal')
    ax.grid(True)
    ax.set_title("Bouncing Aircraft Simulation ")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Height (m)")

    #ground line
    ax.axhline(0, color='black', linewidth=4, label='Ground')

    #The aircraft: we use an ellipse to allow it to squish
    #start it as a circle (width=2r, height=2r)
    ball = patches.Ellipse((0, y_log[0]), width=2*r, height=2*r, 
                        fc='gray', ec='black', linewidth=2)
    ax.add_patch(ball)

    #info text
    text_box = ax.text(0.05, 0.95, '', transform=ax.transAxes)

    def init():
        ball.set_center((0, y_log[0]))
        text_box.set_text('')
        return ball, text_box

    def animate(i):
        phys_y = y_log[i] #the mathematical center of mass
        time = t_log[i]
        
        if phys_y >= r:
            #case a: in the air (circle)
            vis_h = 2 * r
            vis_w = 2 * r
            vis_y = phys_y #visual center matches physics center
            ball.set_facecolor('gray')
        else:
            #case b: on ground (squished)
            #we define visual height based on how deep the mass sank
            #formula: visual Height = radius + physics_position
            #(if y=r -> height=2r. if y=-r -> height=0)
            vis_h = max(0.1, r + phys_y) 
            
            #expand width slightly to preserve volume 
            vis_w = 2 * r + (2*r - vis_h) * 0.5
            
            #place center at half-height so bottom stays at 0
            vis_y = vis_h / 2.0
            
        #apply properties to the patch
        ball.height = vis_h
        ball.width = vis_w
        ball.set_center((0, vis_y))
        
        text_box.set_text(f'Time: {time:.2f} s\nHeight: {phys_y:.2f} m')
        
        return ball, text_box

    #run Animation
    ani = animation.FuncAnimation(fig, animate, frames=len(t), 
                                interval=dt*1000, blit=True, init_func=init)

    plt.show()

def part_b(k, m, r, b):

    #equilibrium conditions
    ueq = -125.0 #equilibrium propulsion force in N (calculated for g=0)
    yeq = 1.0    #equilibrium height
    k_wall = 100000.0 #huge stiffness for concrete

    #linear model matrices 
    A = np.array([[0, 1],
                  [-(k/m), 0]]) # Damping is 0 in linearization
    B = np.array([[0],
                  [1/m]])
    
    #initial conditions
    y0 = 1.5 #initial height in m (Start close to equilibrium for linearization to work)
    v0 = 0 #initial velocity in m/s
    dt = 0.001 #time step in seconds
    tf = 20.0 #final time in seconds (Increased to see oscillation)
    t = np.arange(0,tf,dt)

    #u is the deviation from equilibrium. For Part B, input is constant ueq.
    u_tilde = 0 #linear input deviation

    #non-Linear Variables
    y = y0
    ydot = v0
    yddot = 0
    
    #linear Variables (Added)
    #x_lin = [position_deviation, velocity_deviation]
    x_lin = np.array([[y0 - yeq], 
                      [v0]])

    Felastic = 0
    Fpropulsion = ueq #constant force 

    v_log = np.array([])
    y_log = np.array([])
    y_lin_log = np.array([]) #log for linear model
    t_log = np.array([])

    #simulation loop
    for i in range (len(t)):
        
        #non linear calculations
        #calculate forces
        #elastic force only acts when y<r (contact with ground)   
        if y<r: 
            Felastic = k*(r-y)
        else:
            Felastic = 0

        if y <= 0: #prevent going below ground
            F_wall = k_wall * (0 - y) # push back hard
            Felastic = Felastic + F_wall # Add wall force
        
        #force calulations
        Fdamping = -b*np.linalg.norm(ydot)*ydot # v^2 damping
        
        #net force (sum of all forces)
        Sf = Fpropulsion + Felastic + Fdamping 

        #update acceleration
        yddot = Sf/m
        
        #update velocity
        ydot = ydot + yddot*dt
        
        #update position
        y = y + ydot*dt

        #linear calculations
        #xdot = Ax + Bu
        u_vec = np.array([[u_tilde]])
        xdot = (A @ x_lin) + (B * u_vec) # Matrix multiplication
        
        # Euler update for linear
        x_lin = x_lin + xdot * dt
        y_linear_abs = x_lin[0,0] + yeq # Convert back to absolute height

        #log data for plotting
        v_log = np.append(v_log, ydot)
        y_log = np.append(y_log, y)
        y_lin_log = np.append(y_lin_log, y_linear_abs)
        t_log = np.append(t_log, t[i]) # Fix: append scalar t[i]

        #print status every 3 seconds (approx)
        if i % 300 == 0:
            print(f"Time: {i*dt:.2f} s, NL Height: {y:.2f} m, Lin Height: {y_linear_abs:.2f}")

    plt.figure(figsize=(10, 8))

    #plot position
    plt.subplot(3, 1, 1)
    plt.plot(t, y_lin_log, 'r--', label='Linear Model', linewidth=2) # Added Linear
    plt.plot(t, y_log, 'b-', label='Non-Linear Height (y)', alpha=0.7)
    plt.axhline(yeq, color='g', linestyle=':', label='Equilibrium (1m)')
    plt.ylabel('Height (m)')
    plt.legend()
    plt.grid(True)
    plt.title('Part B: Linear vs Non-Linear Response')

    #plot velocity
    plt.subplot(3, 1, 2)
    plt.plot(t, v_log, color='orange', label='Velocity (v)')
    plt.ylabel('Velocity (m/s)')
    plt.grid(True)

    #plot phase portrait
    plt.subplot(3, 1, 3)
    plt.plot(y_log, v_log, color='green')
    plt.xlabel('Height (m)')
    plt.ylabel('Velocity (m/s)')
    plt.title('Phase Portrait (Non-Linear)')
    plt.grid(True)

    plt.tight_layout()
    plt.show()

    #animation setup
    fig, ax = plt.subplots(figsize=(6, 8))

    #setup Plot
    ax.set_xlim(-5, 5)
    ax.set_ylim(-1, 8)  
    ax.set_aspect('equal')
    ax.grid(True)
    ax.set_title("Part B: Simulation (Linear vs Non-Linear)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Height (m)")

    #ground line
    ax.axhline(0, color='black', linewidth=4, label='Ground')
    ax.axhline(yeq, color='green', linestyle='--', label='Equilibrium')

    #The aircraft: we use an ellipse to allow it to squish
    #start it as a circle (width=2r, height=2r)
    ball = patches.Ellipse((0, y_log[0]), width=2*r, height=2*r, 
                        fc='gray', ec='black', linewidth=2)
    ax.add_patch(ball)

    #info text
    text_box = ax.text(0.05, 0.95, '', transform=ax.transAxes)

    def init():
        ball.set_center((0, y_log[0]))
        text_box.set_text('')
        return ball, text_box
    speedup = 100  #speed up the animation by this factor
    def animate(i): 
        idx = i * speedup 
        
        if idx >= len(t): return ball, text_box
        
        phys_y = y_log[idx]
        lin_y = y_lin_log[idx]
        time = t_log[idx]
        
        if phys_y >= r:
            #case a: in the air (circle)
            vis_h = 2 * r
            vis_w = 2 * r
            vis_y = phys_y #visual center matches physics center
            ball.set_facecolor('gray')
        else:
            #case b: on ground (squished)
            #we define visual height based on how deep the mass sank
            #formula: visual Height = radius + physics_position
            #(if y=r -> height=2r. if y=-r -> height=0)
            vis_h = max(0.1, r + phys_y) 
            
            #expand width slightly to preserve volume 
            vis_w = 2 * r + (2*r - vis_h) * 0.5
            
            #place center at half-height so bottom stays at 0
            vis_y = vis_h / 2.0
            
        #apply properties to the patch
        ball.height = vis_h
        ball.width = vis_w
        ball.set_center((0, vis_y))
        
        text_box.set_text(f'Time: {time:.2f} s\nNL Height: {phys_y:.2f} m\nLin Height: {lin_y:.2f} m')
        
        return ball, text_box

    #run Animation (Sub-sampled for speed if needed, here every frame)
    ani = animation.FuncAnimation(fig, animate, frames=len(t) // speedup, 
                                interval=20, blit=True, init_func=init) # interval in ms

    plt.show()


def part_c(k, m, r, b):
    ueq = -125.0 #equilibrium propulsion force in N (calculated for g=0)
    yeq = 1.0    #equilibrium height
    k_wall = 100000.0 #huge stiffness for concrete
    K = np.array([173.55, 250])  #state feedback gains [position, velocity]
    y0 = 4.0 #initial height in m
    v0 = 0 #initial velocity in m/s
    dt = 0.01 #time step in seconds
    tf = 15.0 #final time in seconds
    t = np.arange(0,tf,dt)
    N=len(t)

    y_log = np.zeros(N)
    v_log = np.zeros(N)
    u_log = np.zeros(N)

    y = y0
    ydot = v0

    for i in range(N):

        y_tilde = y - yeq
        v_tilde = ydot
        x_tilde = np.array([[y_tilde],
                            [v_tilde]])
        u_tilde = -K @ x_tilde

        u = ueq + u_tilde[0]

        #calculate forces
        Fdamping = -b*np.linalg.norm(ydot)*ydot #damping
        if y < r:
            Felastic = k*(r - y)
        else:
            Felastic = 0

        SF = u + Felastic + Fdamping

        #update state
        ydot = ydot + SF / m * dt
        y = y + ydot * dt

        #log values
        y_log[i] = y
        v_log[i] = ydot
        u_log[i] = u
        
        if i % 300 == 0:
            print(f"Time: {i*dt:.2f} s, Height: {y:.2f} m, Velocity: {ydot:.2f} m/s, Control Input: {u:.2f} N")

    plt.figure(figsize=(10, 8))
    #plot position
    plt.subplot(3, 1, 1)
    plt.plot(t, y_log, label='Height (y)')
    plt.axhline(yeq, color='r', linestyle='--', label='Target (y=1m)')
    plt.ylabel('Height (m)')
    plt.title('Part C: Height with State Feedback Control')
    plt.legend()
    plt.grid(True)

    #plot velocity
    plt.subplot(3, 1, 2)
    plt.plot(t, v_log, color='orange', label='Velocity (v)')
    plt.ylabel('Velocity (m/s)')
    plt.grid(True)
    #plot control input
    plt.subplot(3, 1, 3)
    plt.plot(t, u_log, color='green', label='Control Input (u)')
    plt.ylabel('Control Input (N)')
    plt.xlabel('Time (s)')
    plt.grid(True)
    plt.tight_layout()
    plt.show()


    #animation
    fig, ax = plt.subplots(figsize=(6, 8))

    ax.set_xlim(-5, 5)
    ax.set_ylim(-1, max(y0+1, 5))  
    ax.set_aspect('equal')
    ax.grid(True)
    ax.set_title("Controlled Landing Animation")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Height (m)")

    #ground
    ax.axhline(0, color='black', linewidth=4, label='Ground')
    #target Line
    ax.axhline(yeq, color='red', linestyle='--', alpha=0.5, label='Target Height')

    #aircraft Body
    ball = patches.Ellipse((0, y_log[0]), width=2*r, height=2*r, 
                           fc='cyan', ec='black', linewidth=2)
    ax.add_patch(ball)
    
    text_box = ax.text(0.05, 0.95, '', transform=ax.transAxes)

    def init():
        ball.set_center((0, y_log[0]))
        text_box.set_text('')
        return ball, text_box

    def animate(i):
        #speed up animation 
        idx = i 
        if idx >= len(t): return ball, text_box
        
        phys_y = y_log[idx]
        u_curr = u_log[idx]
        
        #squishing logic
        if phys_y < r:
             #case: Touching ground -> Squish
             #prevent visual inversion if it goes too deep (though controller should prevent this)
             vis_h = max(0.1, r + phys_y)
             vis_w = 2 * r + (2*r - vis_h) * 0.5
             vis_y = vis_h / 2.0
        else:
             #case: In air
             vis_h = 2 * r
             vis_w = 2 * r
             vis_y = phys_y

        ball.height = vis_h
        ball.width = vis_w
        ball.set_center((0, vis_y))
        
    

        text_box.set_text(f'Time: {t[idx]:.2f} s\nHeight: {phys_y:.2f} m\nControl u: {u_curr:.1f} N')
        
        return ball, text_box

    #create Animation
    step = 5 #skip frames for speed
    ani = animation.FuncAnimation(fig, animate, frames=range(0, N, step), 
                                  interval=20, blit=True, init_func=init)

    plt.show()

#main execution
#uncomment the part you want to run or uncomment all to run sequentially

#run part a.1
part_a(grv, k, m, r, b)

#run part b.1
#part_b(k, m, r, b)

#run part c.1
#part_c(k, m, r, b)
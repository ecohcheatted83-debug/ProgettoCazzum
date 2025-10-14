% Representation-Free Model Predictive Control for Dynamic Quadruped Panther
% Author: Yanran Ding
% Last modified: 2020/12/21
% 
% Code accompanying the paper:
% Yanran Ding, Abhishek Pandala, Chuanzheng Li, Young-Ha Shin, Hae-Won Park
% "Representation-Free Model Predictive Control for Dynamic Motions in Quadrupeds"
% Transactions on Robotics
% 
% preprint available at: https://arxiv.org/abs/2012.10002
% video available at: https://www.youtube.com/watch?v=iMacEwQisoQ&t=101s

%% initialization
clear all;close all;clc
addpath fcns fcns_MPC

%% --- parameters ---
% ---- gait ----
% 0-trot; 1-bound; 2-pacing 3-gallop; 4-trot run; 5-crawl
gait = 0; 
p = get_params(gait);
p.playSpeed =1;
p.flag_movie = 1;       % 1 - make movie

% Mission definition: start plus three exploration rooms
mission.locations = [0.0 0.8 1.4 0.2;  % x coordinates
                     0.0 0.5 -0.3 1.1];% y coordinates
mission.goal_names = {'Start','Room A','Room B','Room C'};
mission.current_index = 2;             % first goal to visit after the start
mission.visited = false(1,size(mission.locations,2));
mission.visited(1) = true;
mission.position_tolerance = 0.08;
mission.slowdown_radius = 0.4;
mission.cruise_speed = 0.35;
mission.kp_position = 0.8;
mission.kd_velocity = 1.5;
mission.completed = false;
mission.history = [];
mission.goal_index_log = [];
mission.mass_estimate = [];
mission.force_bias_log = [];
mission.current_goal = mission.locations(:,mission.current_index);

p.use_waypoint_planner = true;
p.mission = mission;

% Estimator parameters for coping with mass uncertainty
estimator.mass_gain = 0.15;
estimator.bias_gain = 3.0;
estimator.force_bias_z = 0;

dt_sim = p.simTimeStep;
SimTimeDuration = 4.5;  % [sec]
MAX_ITER = floor(SimTimeDuration/p.simTimeStep);

% desired trajectory
p.acc_d = 1;
p.vel_d = [0.5;0];
p.yaw_d = 0;

%% Model Predictive Control
% --- initial condition ---
% Xt = [pc dpc vR wb pf]': [30,1]
if gait == 1
    [p,Xt,Ut] = fcn_bound_ref_traj(p);
else
    [Xt,Ut] = fcn_gen_XdUd(0,[],[1;1;1;1],p);
end

% Initialize estimator and mission logs
mission.history(end+1,:) = Xt(1:3)';
mission.goal_index_log(end+1,1) = mission.current_index;
mission.mass_estimate(end+1,1) = p.mass_est;
mission.force_bias_log(end+1,1) = estimator.force_bias_z;
prev_velocity = Xt(4:6);

% --- logging ---
tstart = 0;
tend = dt_sim;

[tout,Xout,Uout,Xdout,Udout,Uext,FSMout] = deal([]);

% --- simulation ----
h_waitbar = waitbar(0,'Calculating...');
tic
for ii = 1:MAX_ITER
    % --- localization and mission update ---
    current_pose = Xt(1:3);
    goal_xy = mission.locations(:,mission.current_index);
    if norm(current_pose(1:2) - goal_xy) <= mission.position_tolerance
        mission.visited(mission.current_index) = true;
        if mission.current_index < size(mission.locations,2)
            mission.current_index = mission.current_index + 1;
        else
            mission.completed = true;
        end
    end
    if mission.completed
        mission.current_goal = mission.locations(:,end);
    else
        mission.current_goal = mission.locations(:,mission.current_index);
    end
    p.mission = mission;

    % --- time vector ---
    t_ = dt_sim * (ii-1) + p.Tmpc * (0:p.predHorizon-1);
    
    % --- FSM ---
    if gait == 1

        [FSM,Xd,Ud,Xt] = fcn_FSM_bound(t_,Xt,p);
    else
        [FSM,Xd,Ud,Xt] = fcn_FSM(t_,Xt,p);
    end

    % --- MPC ----
    % form QP
    [H,g,Aineq,bineq,Aeq,beq] = fcn_get_QP_form_eta(Xt,Ut,Xd,Ud,p);

    % Solve QP with qpSWIFT
    try
        [zval,basic_info] = qpSWIFT(sparse(H),g,sparse(Aeq),beq,sparse(Aineq),bineq);
    catch solverErr
        warning('qpSWIFT failed at iteration %d: %s',ii,solverErr.message);
        zval = zeros(size(g));
        basic_info.ExitFlag = -1;
    end
    if isstruct(basic_info) && isfield(basic_info,'ExitFlag') && basic_info.ExitFlag ~= 0
        warning('qpSWIFT exit flag %d at iteration %d',basic_info.ExitFlag,ii);
    end

    Ut = Ut + zval(1:12);

    % Momentum observer compensation (vertical component)
    if abs(estimator.force_bias_z) > 1e-6
        Ut(3:3:12) = Ut(3:3:12) + estimator.force_bias_z/4;
    end
    
    % --- external disturbance ---
    [u_ext,p_ext] = fcn_get_disturbance(tstart,p);
    p.p_ext = p_ext;        % position of external force
    u_ext = 0*u_ext;
    
    % --- simulate ---
    [t,X] = ode45(@(t,X)dynamics_SRB(t,X,Ut,Xd,0*u_ext,p),[tstart,tend],Xt);
    
    
    % --- update ---
    Xt = X(end,:)';

    % --- adaptive mass estimation using momentum observer ---
    current_velocity = Xt(4:6);
    ddpc_meas = (current_velocity - prev_velocity) / dt_sim;
    prev_velocity = current_velocity;

    f_total = reshape(Ut,[3,4]);
    totalFz = sum(f_total(3,:));
    denom = ddpc_meas(3) + p.g;
    mass_est = p.mass_est;
    if abs(denom) > 1e-3
        measured_mass = totalFz / denom;
        mass_est = (1 - estimator.mass_gain) * mass_est + estimator.mass_gain * measured_mass;
    end
    mass_est = min(max(mass_est,p.mass_min),p.mass_max);
    p.mass_est = mass_est;
    p.mass = mass_est;

    residual_z = mass_est * (ddpc_meas(3) + p.g) - totalFz;
    estimator.force_bias_z = estimator.force_bias_z + estimator.bias_gain * residual_z * dt_sim;
    max_bias = 0.25 * p.mass_true * p.g;
    estimator.force_bias_z = min(max(estimator.force_bias_z,-max_bias),max_bias);

    mission.mass_estimate(end+1,1) = mass_est;
    mission.force_bias_log(end+1,1) = estimator.force_bias_z;
    mission.history(end+1,:) = Xt(1:3)';
    mission.goal_index_log(end+1,1) = mission.current_index;
    p.mission = mission;
    tstart = tend;
    tend = tstart + dt_sim;
    
    % --- log ---  
    lent = length(t(2:end));
    tout = [tout;t(2:end)];
    Xout = [Xout;X(2:end,:)];
    Uout = [Uout;repmat(Ut',[lent,1])];
    Xdout = [Xdout;repmat(Xd(:,1)',[lent,1])];
    Udout = [Udout;repmat(Ud(:,1)',[lent,1])];
    Uext = [Uext;repmat(u_ext',[lent,1])];
    FSMout = [FSMout;repmat(FSM',[lent,1])];
    
waitbar(ii/MAX_ITER,h_waitbar,'Calculating...');
end
close(h_waitbar)
fprintf('Calculation Complete!\n')
toc

visited_names = mission.goal_names(logical(mission.visited));
fprintf('Visited sequence: %s\n',strjoin(visited_names,' -> '));
if mission.completed
    fprintf('All exploration rooms have been visited.\n');
else
    fprintf('Mission still pending at goal %s.\n',mission.goal_names{mission.current_index});
end

p.mission = mission;

%% Animation
[t,EA,EAd] = fig_animate(tout,Xout,Uout,Xdout,Udout,Uext,p);






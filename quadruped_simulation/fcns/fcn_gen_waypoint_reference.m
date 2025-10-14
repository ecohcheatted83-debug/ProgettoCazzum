function [Xd,Ud] = fcn_gen_waypoint_reference(t,Xt,bool_inStance,p)
%FCN_GEN_WAYPOINT_REFERENCE Generate horizon references for sequential mission goals.
%   This routine produces position and velocity references so that the robot
%   walks towards the active exploration waypoint defined in p.mission.
%
%   The controller keeps the nominal height, steers the yaw to face the goal
%   direction and distributes the vertical ground reaction forces according
%   to the current estimate of the robot mass.
%
%   Inputs:
%       t               prediction time stamps [1 x predHorizon]
%       Xt              current state vector [30 x 1]
%       bool_inStance   stance schedule from FSM [4 x predHorizon]
%       p               parameter structure
%
%   Outputs:
%       Xd              desired state trajectory [30 x predHorizon]
%       Ud              desired ground reaction forces [12 x predHorizon]
%
n_hor = size(bool_inStance,2);
Xd = zeros(30,n_hor);
Ud = zeros(12,n_hor);

pc = Xt(1:3);
R_now = reshape(Xt(7:15),[3,3]);

mission = struct();
if isfield(p,'mission')
    mission = p.mission;
end

if isfield(mission,'current_goal')
    goal_xy = mission.current_goal(:);
else
    goal_xy = pc(1:2);
end

if isfield(mission,'cruise_speed')
    cruise_speed = mission.cruise_speed;
else
    cruise_speed = 0.3;
end

if isfield(mission,'slowdown_radius')
    slowdown_radius = mission.slowdown_radius;
else
    slowdown_radius = 0.2;
end

if isfield(mission,'position_tolerance')
    position_tol = mission.position_tolerance;
else
    position_tol = 0.05;
end

if isfield(mission,'kp_position')
    kp_xy = mission.kp_position;
else
    kp_xy = 1.0;
end

if isfield(mission,'kd_velocity')
    kd_xy = mission.kd_velocity;
else
    kd_xy = 2.0;
end

if isfield(p,'mass_est')
    mass_ref = p.mass_est;
elseif isfield(p,'mass')
    mass_ref = p.mass;
else
    mass_ref = p.mass_true;
end

z_des = p.z0;

goal_vector = goal_xy - pc(1:2);
distance_to_goal = norm(goal_vector);
if distance_to_goal > 1e-6
    dir_unit = goal_vector / distance_to_goal;
else
    dir_unit = [0;0];
end

% Desired yaw: follow direction if moving, otherwise keep current yaw
if distance_to_goal > position_tol
    yaw_des = atan2(dir_unit(2),dir_unit(1));
else
    yaw_des = atan2(R_now(2,1),R_now(1,1));
end

R_des = rz(yaw_des) * ry(0) * rx(0);

for ii = 1:n_hor
    tau = max(t(ii) - t(1),0);

    % Projected travel distance considering simple speed profile
    if distance_to_goal <= position_tol
        travel = distance_to_goal;
        vel_xy = [0;0];
    else
        ramp_speed = cruise_speed;
        if distance_to_goal < slowdown_radius
            ramp_speed = cruise_speed * (distance_to_goal/slowdown_radius);
        end
        travel = min(distance_to_goal, ramp_speed * tau);
        if travel >= distance_to_goal - position_tol
            vel_xy = [0;0];
        else
            vel_xy = ramp_speed * dir_unit;
        end
    end

    pos_xy = pc(1:2) + dir_unit * travel;
    if distance_to_goal <= position_tol
        pos_xy = goal_xy;
    end

    % Feedback shaping to avoid steady-state error near the goal
    pos_error = goal_xy - pos_xy;
    vel_ff = vel_xy + kp_xy * pos_error - kd_xy * vel_xy;

    pc_d = [pos_xy; z_des];
    dpc_d = [vel_ff; 0];

    Xd(:,ii) = [pc_d;
                dpc_d;
                reshape(R_des,[9,1]);
                zeros(3,1);
                reshape(p.Rground * p.pf34,[12,1])];

    sum_inStance = sum(bool_inStance(:,ii));
    if sum_inStance == 0
        Ud(:,ii) = zeros(12,1);
    else
        Fz = bool_inStance(:,ii) * (mass_ref * p.g / sum_inStance);
        Ud(:,ii) = reshape([zeros(2,4);Fz'],[12,1]);
    end
end

end

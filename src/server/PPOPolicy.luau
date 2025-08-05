--- Actor–Critic policy net for PPO
local PPO = {}

-- network dims
PPO.INPUT_SIZE  = 3 + 3 + 3 + 1            -- pos (3), vel (3), rel-to-goal (3), grounded (1)
PPO.HIDDEN_SIZE = 64
-- actor head: 2D movement + 1 jump logit
PPO.ACT_DIM     = 3
-- critic head: scalar value
PPO.CRITIC_DIM  = 1

-- hyperparams
PPO.CLIP_EPS    = 0.2
PPO.LR_ACTOR    = 1e-3
PPO.LR_CRITIC   = 1e-3
PPO.ENT_COEF    = 1e-2
PPO.VF_COEF     = 0.5
PPO.GAMMA       = 0.99
PPO.LAMBDA      = 0.95
PPO.EPOCHS      = 4
PPO.MINI_BATCH  = 32
PPO.TRAJ_LEN    = 256

-- simple MLP helper
local function initMatrix(rows, cols, scale)
    local M = {}
    for i=1,rows do
        M[i] = {}
        for j=1,cols do
            M[i][j] = (math.random()*2-1)*scale
        end
    end
    return M
end

local function matmul(x, W)
    local y = {}
    for j=1,#W[1] do
        local s=0
        for i=1,#x do s += x[i]*W[i][j] end
        y[j] = s
    end
    return y
end

local function addb(x, b)
    for i=1,#x do x[i] += b[i] end
    return x
end

local function relu(x) for i=1,#x do x[i]=math.max(0,x[i]) end return x end
local function tanh(x)  for i=1,#x do x[i]=math.tanh(x[i]) end return x end

-- build weights
function PPO.new()
    local self = setmetatable({}, {__index=PPO})
    -- shared layer
    self.W1 = initMatrix(PPO.INPUT_SIZE, PPO.HIDDEN_SIZE, 0.1)
    self.b1 = table.create(PPO.HIDDEN_SIZE, 0)
    -- actor head
    self.Wa = initMatrix(PPO.HIDDEN_SIZE, PPO.ACT_DIM,    0.1)
    self.ba = table.create(PPO.ACT_DIM, 0)
    -- critic head
    self.Wc = initMatrix(PPO.HIDDEN_SIZE, PPO.CRITIC_DIM, 0.1)
    self.bc = table.create(PPO.CRITIC_DIM, 0)
    return self
end

-- forward: returns action sample {dx, dz, jump}, logπ, and V(s)
function PPO:forward(obs)
    -- shared
    local h = addb(matmul(obs, self.W1), self.b1)
    h = relu(h)
    -- actor
    local logits = addb(matmul(h, self.Wa), self.ba)
    -- split [μ_dx, μ_dz, logit_jump]
    local mu    = {logits[1], logits[2]}
    local logitj= logits[3]
    -- Gaussian policy on dx/dz (σ fixed)
    local sigma = 1.0
    local dx = mu[1] + sigma*math.sqrt(-2*math.log(math.random()))*math.cos(2*math.pi*math.random())
    local dz = mu[2] + sigma*math.sqrt(-2*math.log(math.random()))*math.sin(2*math.pi*math.random())
    local pj = 1/(1+math.exp(-logitj)) -- jump prob
    local jump = (math.random()<pj) and 1 or 0
    -- log-prob
    local logp_cont = -0.5*((dx-mu[1])^2+(dz-mu[2])^2)/sigma^2 - math.log(2*math.pi*sigma)
    local logp_disc = jump==1 and math.log(pj+1e-8) or math.log(1-pj+1e-8)
    local logp = logp_cont + logp_disc
    -- critic
    local v = addb(matmul(h, self.Wc), self.bc)[1]
    return {dx, dz, jump}, logp, v
end

return PPO

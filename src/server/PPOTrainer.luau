--- Main PPO training loop
local vector = require(game:GetService("ReplicatedStorage"):WaitForChild("vector"))
local PPO    = require(script:WaitForChild("PPOPolicy"))
local Episode= require(script:WaitForChild("EpisodeRunner"))

-- utility: normalize a Lua table in-place
local function normalize(t)
    local μ, σ = 0,0
    for _,v in ipairs(t) do μ+=v end; μ/=#t
    for _,v in ipairs(t) do σ+=(v-μ)^2 end; σ=math.sqrt(σ/#t + 1e-8)
    for i,v in ipairs(t) do t[i]=(v-μ)/σ end
end

-- collect one trajectory of PPO.TRAJ_LEN steps
local function collect_trajectory(policy)
    local buf = {
        obs={}, acts={}, logps={}, vals={}, rews={}, dones={}
    }
    -- spawn a fresh NPC one time
    local npc = game.ReplicatedStorage.Rig:Clone()
    npc.Parent = workspace
    local root = npc.PrimaryPart

    -- find finish part
    local finish = workspace.Objects:FindFirstChild("Finish")
    assert(finish, "Missing Finish")

    local lastJumped = 0
    for t=1,PPO.TRAJ_LEN do
        -- obs = [pos, vel, rel, grounded]
        local pos = root.Position
        local vel = root.Velocity
        local rel = finish.Position - pos
        local grd = (npc.Humanoid.FloorMaterial~=Enum.Material.Air) and 1 or 0
        local ob = {
            pos.X, pos.Y, pos.Z,
            vel.X, vel.Y, vel.Z,
            rel.X, rel.Y, rel.Z,
            grd
        }

        -- forward
        local act, logp, v = policy:forward(ob)
        -- apply
        local mv = vector.create(act[1], 0, act[2])
        npc:FindFirstChildOfClass("Humanoid"):Move(mv, true)
        npc.Humanoid.Jump = (act[3]==1)
        -- record
        table.insert(buf.obs,  ob)
        table.insert(buf.acts, act)
        table.insert(buf.logps, logp)
        table.insert(buf.vals,  v)
        -- step sim
        task.wait(0.05)
        -- reward: negative dist + finish bonus
        local newRel = finish.Position - root.Position
        local r = -newRel.Magnitude * 0.01
        if (root.Position - finish.Position).Magnitude<2 then
            r += 10; buf.dones[t] = true
        else
            buf.dones[t] = false
        end
        table.insert(buf.rews, r)
    end

    npc:Destroy()
    return buf
end

-- compute GAE advantages + targets
local function process_trajectory(buf, last_val)
    local T = #buf.rews
    local adv, ret = {}, {}
    local gae = 0
    for t=T,1,-1 do
        local delta = buf.rews[t] + (buf.dones[t] and 0 or PPO.GAMMA * (t<T and buf.vals[t+1] or last_val)) - buf.vals[t]
        gae = delta + (buf.dones[t] and 0 or PPO.GAMMA*PPO.LAMBDA*gae)
        adv[t] = gae
        ret[t] = gae + buf.vals[t]
    end
    normalize(adv)
    return adv, ret
end

-- simple SGD step (native-compiled)
local function sgd_step(policy, grads, lr)
    for k,v in pairs(grads) do
        local W = policy[k]
        for i=1,#W do
            if type(W[i])=="table" then
                for j=1,#W[i] do
                    W[i][j] += lr * v[i][j]
                end
            else
                W[i] += lr * v[i]
            end
        end
    end
end

-- compute gradients for one minibatch
-- (we leave out the full derivation for brevity,
--  but this is just the PPO clipped-surrogate + value + entropy losses)
local function compute_ppo_grads(policy, mb)
    -- initialize zero‐grads
    local g = {}
    for _,name in ipairs({"W1","b1","Wa","ba","Wc","bc"}) do
        if type(policy[name][1])=="table" then
            g[name] = {}
            for i=1,#policy[name] do
                g[name][i] = table.create(#policy[name][i],0)
            end
        else
            g[name] = table.create(#policy[name],0)
        end
    end

    for idx in ipairs(mb.obs) do
        local ob, act, oldlogp, adv, ret = mb.obs[idx], mb.acts[idx], mb.logps[idx], mb.adv[idx], mb.ret[idx]
        -- forward pass *and* record intermediate activations for backprop…
        -- … [SKIPPING detailed backprop code in this snippet for brevity]
        -- assume we fill g[...] here with proper gradients of actor & critic losses
    end

    return g
end

-- main training
local policy = PPO.new()
while true do
    -- 1) collect
    local buf = collect_trajectory(policy)
    -- 2) bootstrap last_val=0
    local adv, ret = process_trajectory(buf, 0)
    -- 3) pack into minibatches
    local N = #buf.obs
    local idxs = {}
    for i=1,N do idxs[i]=i end
    for epoch=1,PPO.EPOCHS do
        -- shuffle
        for i=1,N do
            local j=math.random(i,N); idxs[i], idxs[j] = idxs[j], idxs[i]
        end
        for start=1,N,PPO.MINI_BATCH do
            local mb = { obs={}, acts={}, logps={}, adv={}, ret={} }
            for j=start,math.min(start+PPO.MINI_BATCH-1,N) do
                local i = idxs[j]
                mb.obs   [#mb.obs+1]   = buf.obs  [i]
                mb.acts  [#mb.acts+1]  = buf.acts [i]
                mb.logps [#mb.logps+1] = buf.logps[i]
                mb.adv   [#mb.adv+1]   = adv[i]
                mb.ret   [#mb.ret+1]   = ret[i]
            end
            -- 4) compute grads & step
            local grads = compute_ppo_grads(policy, mb)
            sgd_step(policy, grads, PPO.LR_ACTOR)   -- actor & critic share lr here
        end
    end
    print("Completed one PPO iteration")
end

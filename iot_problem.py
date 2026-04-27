import numpy as np
import time
import matplotlib.pyplot as plt

K = 3
gamma = 0.9

B = 100
stateGrid = np.arange(-B, B + 1)
numStates = len(stateGrid)
stateToIndex = {state: index for index, state in enumerate(stateGrid)}

actionGrid = np.array([0, 1])
lambdaByPhase = [80.0, 100.0, 120.0]

noiseValues = np.arange(-5, 6)
noisePmfByPhase = [
    np.array([0.01, 0.03, 0.05, 0.09, 0.14, 0.18, 0.14, 0.09, 0.05, 0.03, 0.01]),
    np.array([0.00, 0.04, 0.08, 0.12, 0.16, 0.20, 0.16, 0.12, 0.08, 0.04, 0.00]),
    np.array([0.12, 0.09, 0.10, 0.10, 0.10, 0.08, 0.10, 0.10, 0.10, 0.09, 0.12])
]


def clippedState(state):
    if state < -B:
        return -B
    if state > B:
        return B
    return state


def stageCost(state, action, phase):
    return lambdaByPhase[phase] * action + (1 - action) * (state ** 2)


def computeQValue(state, action, phase, nextValue):
    total = 0.0
    noisePmf = noisePmfByPhase[phase]

    for noiseIndex, noise in enumerate(noiseValues):
        probability = noisePmf[noiseIndex]

        if action == 0:
            nextState = clippedState(state + noise)
        else:
            nextState = clippedState(noise)

        nextIndex = stateToIndex[nextState]
        total += probability * nextValue[nextIndex]

    return stageCost(state, action, phase) + gamma * total


def greedyAction(state, phase, nextValue):
    bestAction = actionGrid[0]
    bestCost = float("inf")

    for action in actionGrid:
        qValue = computeQValue(state, action, phase, nextValue)
        if qValue < bestCost:
            bestCost = qValue
            bestAction = action

    return bestAction, bestCost


def phaseSweepValueIteration(tolerance=1e-8, maxIterations=5000):
    valueByPhase = np.zeros((K, numStates))
    policyByPhase = np.zeros((K, numStates), dtype=int)

    for iteration in range(maxIterations):
        oldReferenceValue = valueByPhase[0].copy()
        newValueByPhase = valueByPhase.copy()
        newPolicyByPhase = policyByPhase.copy()

        for phase in range(K - 1, -1, -1):
            if phase == K - 1:
                nextValue = oldReferenceValue
            else:
                nextValue = newValueByPhase[phase + 1]

            for stateIndex, state in enumerate(stateGrid):
                bestAction, bestCost = greedyAction(state, phase, nextValue)
                newValueByPhase[phase, stateIndex] = bestCost
                newPolicyByPhase[phase, stateIndex] = bestAction

        referenceChange = np.max(np.abs(newValueByPhase[0] - oldReferenceValue))
        valueByPhase = newValueByPhase
        policyByPhase = newPolicyByPhase

        if referenceChange < tolerance:
            return valueByPhase, policyByPhase, iteration + 1

    return valueByPhase, policyByPhase, maxIterations


def evaluatePeriodicPolicy(policyByPhase, tolerance=1e-10, maxIterations=10000):
    valueByPhase = np.zeros((K, numStates))

    for iteration in range(maxIterations):
        oldReferenceValue = valueByPhase[0].copy()
        newValueByPhase = valueByPhase.copy()

        for phase in range(K - 1, -1, -1):
            if phase == K - 1:
                nextValue = oldReferenceValue
            else:
                nextValue = newValueByPhase[phase + 1]

            for stateIndex, state in enumerate(stateGrid):
                action = policyByPhase[phase, stateIndex]
                newValueByPhase[phase, stateIndex] = computeQValue(state, action, phase, nextValue)

        referenceChange = np.max(np.abs(newValueByPhase[0] - oldReferenceValue))
        valueByPhase = newValueByPhase

        if referenceChange < tolerance:
            return valueByPhase, iteration + 1

    return valueByPhase, maxIterations


def phaseSweepPolicyImprovement(valueByPhase):
    newPolicyByPhase = np.zeros((K, numStates), dtype=int)
    improvedValueByPhase = np.zeros((K, numStates))
    improvedValueByPhase[0] = valueByPhase[0].copy()

    for phase in range(K - 1, -1, -1):
        if phase == K - 1:
            nextValue = improvedValueByPhase[0]
        else:
            nextValue = improvedValueByPhase[phase + 1]

        for stateIndex, state in enumerate(stateGrid):
            bestAction, bestCost = greedyAction(state, phase, nextValue)
            newPolicyByPhase[phase, stateIndex] = bestAction
            improvedValueByPhase[phase, stateIndex] = bestCost

    return newPolicyByPhase, improvedValueByPhase


def phaseSweepPolicyIteration(maxIterations=500):
    policyByPhase = np.zeros((K, numStates), dtype=int)
    totalEvaluationCycles = 0

    for iteration in range(maxIterations):
        valueByPhase, evaluationCycles = evaluatePeriodicPolicy(policyByPhase)
        totalEvaluationCycles += evaluationCycles

        newPolicyByPhase, _ = phaseSweepPolicyImprovement(valueByPhase)

        if np.array_equal(newPolicyByPhase, policyByPhase):
            return valueByPhase, policyByPhase, iteration + 1, totalEvaluationCycles

        policyByPhase = newPolicyByPhase

    valueByPhase, evaluationCycles = evaluatePeriodicPolicy(policyByPhase)
    totalEvaluationCycles += evaluationCycles
    return valueByPhase, policyByPhase, maxIterations, totalEvaluationCycles


startTime = time.time()
valueVi, policyVi, viIterations = phaseSweepValueIteration()
viTime = time.time() - startTime

startTime = time.time()
valuePi, policyPi, piIterations, piEvaluationCycles = phaseSweepPolicyIteration()
piTime = time.time() - startTime

print("Periodic IoT model")
print("Phase-sweep value iteration completed.")
print("Cycles:", viIterations)
print("Running time (seconds):", round(viTime, 4))
print()
print("Phase-sweep policy iteration completed.")
print("Policy iterations:", piIterations)
print("Policy-evaluation cycles:", piEvaluationCycles)
print("Running time (seconds):", round(piTime, 4))
print()
print("Max value difference between VI and PI:", np.max(np.abs(valueVi - valuePi)))
print("Policies exactly equal:", np.array_equal(policyVi, policyPi))

plt.figure(figsize=(9, 5))
plt.plot(stateGrid, valueVi[0], label="Phase 0 value (VI)")
plt.plot(stateGrid, valueVi[1], label="Phase 1 value (VI)")
plt.plot(stateGrid, valueVi[2], label="Phase 2 value (VI)")
plt.xlabel("Estimation error state")
plt.ylabel("Optimal value")
plt.title("Periodic IoT Problem: Value Functions from Phase-Sweep VI")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("iot_value_vi.png", dpi=300)
plt.show()

plt.figure(figsize=(9, 5))
plt.plot(stateGrid, policyVi[0], label="Phase 0 policy (VI)")
plt.plot(stateGrid, policyVi[1], label="Phase 1 policy (VI)")
plt.plot(stateGrid, policyVi[2], label="Phase 2 policy (VI)")
plt.xlabel("Estimation error state")
plt.ylabel("Optimal action (0 = no transmit, 1 = transmit)")
plt.title("Periodic IoT Problem: Policy Functions from Phase-Sweep VI")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("iot_policy_vi.png", dpi=300)
plt.show()

plt.figure(figsize=(9, 5))
plt.plot(stateGrid, valuePi[0], label="Phase 0 value (PI)")
plt.plot(stateGrid, valuePi[1], label="Phase 1 value (PI)")
plt.plot(stateGrid, valuePi[2], label="Phase 2 value (PI)")
plt.xlabel("Estimation error state")
plt.ylabel("Optimal value")
plt.title("Periodic IoT Problem: Value Functions from Phase-Sweep PI")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("iot_value_pi.png", dpi=300)
plt.show()

plt.figure(figsize=(9, 5))
plt.plot(stateGrid, policyPi[0], label="Phase 0 policy (PI)")
plt.plot(stateGrid, policyPi[1], label="Phase 1 policy (PI)")
plt.plot(stateGrid, policyPi[2], label="Phase 2 policy (PI)")
plt.xlabel("Estimation error state")
plt.ylabel("Optimal action (0 = no transmit, 1 = transmit)")
plt.title("Periodic IoT Problem: Policy Functions from Phase-Sweep PI")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("iot_policy_pi.png", dpi=300)
plt.show()

import numpy as np
import math
import time
import matplotlib.pyplot as plt

K = 2
gamma = 0.9

p = 1.0
cH = 2.0
cS = 5.0

binomialN = 50
lowDemandProb = 0.30
highDemandProb = 0.50

minState = -30
maxState = 70
stateGrid = np.arange(minState, maxState + 1)
numStates = len(stateGrid)
stateToIndex = {state: index for index, state in enumerate(stateGrid)}

maxAction = 60
actionGrid = np.arange(0, maxAction + 1)


def holdingShortageCost(state):
    if state >= 0:
        return cH * state
    return -cS * state


def clippedState(state):
    if state < minState:
        return minState
    if state > maxState:
        return maxState
    return state


def buildBinomialPmf(n, prob):
    pmf = np.zeros(n + 1)
    for w in range(n + 1):
        pmf[w] = math.comb(n, w) * (prob ** w) * ((1 - prob) ** (n - w))
    return pmf


lowDemandPmf = buildBinomialPmf(binomialN, lowDemandProb)
highDemandPmf = buildBinomialPmf(binomialN, highDemandProb)
periodicDemandPmfByPhase = [lowDemandPmf, highDemandPmf]


def computePeriodicQValue(state, action, phase, nextValue, demandPmfByPhase):
    total = 0.0
    postDecisionState = state + action
    demandPmf = demandPmfByPhase[phase]

    for demand, probability in enumerate(demandPmf):
        nextState = clippedState(postDecisionState - demand)
        nextIndex = stateToIndex[nextState]
        total += probability * (holdingShortageCost(nextState) + nextValue[nextIndex])

    return p * action + gamma * total


def periodicGreedyAction(state, phase, nextValue, demandPmfByPhase):
    bestAction = actionGrid[0]
    bestCost = float("inf")

    for action in actionGrid:
        qValue = computePeriodicQValue(state, action, phase, nextValue, demandPmfByPhase)
        if qValue < bestCost:
            bestCost = qValue
            bestAction = action

    return bestAction, bestCost


def phaseSweepValueIteration(demandPmfByPhase, tolerance=1e-8, maxIterations=5000):
    numberOfPhases = len(demandPmfByPhase)
    valueByPhase = np.zeros((numberOfPhases, numStates))
    policyByPhase = np.zeros((numberOfPhases, numStates), dtype=int)

    for cycle in range(maxIterations):
        oldReferenceValue = valueByPhase[0].copy()
        newValueByPhase = valueByPhase.copy()
        newPolicyByPhase = policyByPhase.copy()

        for phase in range(numberOfPhases - 1, -1, -1):
            if phase == numberOfPhases - 1:
                nextValue = oldReferenceValue
            else:
                nextValue = newValueByPhase[phase + 1]

            for stateIndex, state in enumerate(stateGrid):
                bestAction, bestCost = periodicGreedyAction(
                    state, phase, nextValue, demandPmfByPhase
                )
                newValueByPhase[phase, stateIndex] = bestCost
                newPolicyByPhase[phase, stateIndex] = bestAction

        referenceChange = np.max(np.abs(newValueByPhase[0] - oldReferenceValue))

        valueByPhase = newValueByPhase
        policyByPhase = newPolicyByPhase

        if referenceChange < tolerance:
            return valueByPhase, policyByPhase, cycle + 1

    return valueByPhase, policyByPhase, maxIterations


def evaluatePeriodicPolicy(policyByPhase, demandPmfByPhase, tolerance=1e-10, maxCycles=10000):
    numberOfPhases = len(demandPmfByPhase)
    valueByPhase = np.zeros((numberOfPhases, numStates))

    for cycle in range(maxCycles):
        oldReferenceValue = valueByPhase[0].copy()
        newValueByPhase = valueByPhase.copy()

        for phase in range(numberOfPhases - 1, -1, -1):
            if phase == numberOfPhases - 1:
                nextValue = oldReferenceValue
            else:
                nextValue = newValueByPhase[phase + 1]

            for stateIndex, state in enumerate(stateGrid):
                action = policyByPhase[phase, stateIndex]
                newValueByPhase[phase, stateIndex] = computePeriodicQValue(
                    state, action, phase, nextValue, demandPmfByPhase
                )

        referenceChange = np.max(np.abs(newValueByPhase[0] - oldReferenceValue))
        valueByPhase = newValueByPhase

        if referenceChange < tolerance:
            return valueByPhase, cycle + 1

    return valueByPhase, maxCycles


def phaseSweepPolicyImprovement(valueByPhase, demandPmfByPhase):
    numberOfPhases = len(demandPmfByPhase)
    newPolicyByPhase = np.zeros((numberOfPhases, numStates), dtype=int)
    improvedValueByPhase = np.zeros((numberOfPhases, numStates))
    improvedValueByPhase[0] = valueByPhase[0].copy()

    for phase in range(numberOfPhases - 1, -1, -1):
        if phase == numberOfPhases - 1:
            nextValue = improvedValueByPhase[0]
        else:
            nextValue = improvedValueByPhase[phase + 1]

        for stateIndex, state in enumerate(stateGrid):
            bestAction, bestCost = periodicGreedyAction(
                state, phase, nextValue, demandPmfByPhase
            )
            newPolicyByPhase[phase, stateIndex] = bestAction
            improvedValueByPhase[phase, stateIndex] = bestCost

    return newPolicyByPhase, improvedValueByPhase


def phaseSweepPolicyIteration(demandPmfByPhase, maxIterations=500):
    numberOfPhases = len(demandPmfByPhase)
    policyByPhase = np.zeros((numberOfPhases, numStates), dtype=int)
    totalEvaluationCycles = 0

    for iteration in range(maxIterations):
        valueByPhase, evaluationCycles = evaluatePeriodicPolicy(
            policyByPhase, demandPmfByPhase
        )
        totalEvaluationCycles += evaluationCycles

        newPolicyByPhase, _ = phaseSweepPolicyImprovement(valueByPhase, demandPmfByPhase)

        if np.array_equal(newPolicyByPhase, policyByPhase):
            return valueByPhase, policyByPhase, iteration + 1, totalEvaluationCycles

        policyByPhase = newPolicyByPhase

    valueByPhase, evaluationCycles = evaluatePeriodicPolicy(policyByPhase, demandPmfByPhase)
    totalEvaluationCycles += evaluationCycles

    return valueByPhase, policyByPhase, maxIterations, totalEvaluationCycles


def computeHomogeneousQValue(state, action, value, demandPmf):
    total = 0.0
    postDecisionState = state + action

    for demand, probability in enumerate(demandPmf):
        nextState = clippedState(postDecisionState - demand)
        nextIndex = stateToIndex[nextState]
        total += probability * (holdingShortageCost(nextState) + value[nextIndex])

    return p * action + gamma * total


def homogeneousGreedyAction(state, value, demandPmf):
    bestAction = actionGrid[0]
    bestCost = float("inf")

    for action in actionGrid:
        qValue = computeHomogeneousQValue(state, action, value, demandPmf)
        if qValue < bestCost:
            bestCost = qValue
            bestAction = action

    return bestAction, bestCost


def homogeneousValueIteration(demandPmf, tolerance=1e-8, maxIterations=5000):
    value = np.zeros(numStates)
    policy = np.zeros(numStates, dtype=int)

    for iteration in range(maxIterations):
        newValue = np.zeros_like(value)
        newPolicy = np.zeros_like(policy)

        for stateIndex, state in enumerate(stateGrid):
            bestAction, bestCost = homogeneousGreedyAction(state, value, demandPmf)
            newValue[stateIndex] = bestCost
            newPolicy[stateIndex] = bestAction

        change = np.max(np.abs(newValue - value))
        value = newValue
        policy = newPolicy

        if change < tolerance:
            return value, policy, iteration + 1

    return value, policy, maxIterations


def evaluateHomogeneousPolicy(policy, demandPmf, tolerance=1e-10, maxIterations=10000):
    value = np.zeros(numStates)

    for iteration in range(maxIterations):
        newValue = np.zeros_like(value)

        for stateIndex, state in enumerate(stateGrid):
            action = policy[stateIndex]
            newValue[stateIndex] = computeHomogeneousQValue(state, action, value, demandPmf)

        change = np.max(np.abs(newValue - value))
        value = newValue

        if change < tolerance:
            return value, iteration + 1

    return value, maxIterations


def homogeneousPolicyImprovement(value, demandPmf):
    newPolicy = np.zeros(numStates, dtype=int)
    improvedValue = np.zeros(numStates)

    for stateIndex, state in enumerate(stateGrid):
        bestAction, bestCost = homogeneousGreedyAction(state, value, demandPmf)
        newPolicy[stateIndex] = bestAction
        improvedValue[stateIndex] = bestCost

    return newPolicy, improvedValue


def homogeneousPolicyIteration(demandPmf, maxIterations=500):
    policy = np.zeros(numStates, dtype=int)
    totalEvaluationIterations = 0

    for iteration in range(maxIterations):
        value, evaluationIterations = evaluateHomogeneousPolicy(policy, demandPmf)
        totalEvaluationIterations += evaluationIterations

        newPolicy, _ = homogeneousPolicyImprovement(value, demandPmf)

        if np.array_equal(newPolicy, policy):
            return value, policy, iteration + 1, totalEvaluationIterations

        policy = newPolicy

    value, evaluationIterations = evaluateHomogeneousPolicy(policy, demandPmf)
    totalEvaluationIterations += evaluationIterations

    return value, policy, maxIterations, totalEvaluationIterations


def solvePeriodicInventory():
    startTime = time.time()
    valueVi, policyVi, viCycles = phaseSweepValueIteration(periodicDemandPmfByPhase)
    viTime = time.time() - startTime

    startTime = time.time()
    valuePi, policyPi, piIterations, piEvaluationCycles = phaseSweepPolicyIteration(
        periodicDemandPmfByPhase
    )
    piTime = time.time() - startTime

    print("Periodic inventory model")
    print("Phase-sweep value iteration completed.")
    print("Cycles:", viCycles)
    print("Running time (seconds):", round(viTime, 4))
    print()
    print("Phase-sweep policy iteration completed.")
    print("Policy iterations:", piIterations)
    print("Policy-evaluation cycles:", piEvaluationCycles)
    print("Running time (seconds):", round(piTime, 4))
    print()
    print("Max value difference between VI and PI:", np.max(np.abs(valueVi - valuePi)))
    print("Policies exactly equal:", np.array_equal(policyVi, policyPi))
    print("-" * 60)
    print()

    return valueVi, policyVi, viCycles, viTime, valuePi, policyPi, piIterations, piTime, piEvaluationCycles


def solveHomogeneousHighDemandInventory():
    startTime = time.time()
    valueVi, policyVi, viIterations = homogeneousValueIteration(highDemandPmf)
    viTime = time.time() - startTime

    startTime = time.time()
    valuePi, policyPi, piIterations, piEvaluationIterations = homogeneousPolicyIteration(highDemandPmf)
    piTime = time.time() - startTime

    print("Homogeneous high-demand inventory MDP")
    print("Time-homogeneous value iteration completed.")
    print("Iterations:", viIterations)
    print("Running time (seconds):", round(viTime, 4))
    print()
    print("Time-homogeneous policy iteration completed.")
    print("Policy iterations:", piIterations)
    print("Policy-evaluation iterations:", piEvaluationIterations)
    print("Running time (seconds):", round(piTime, 4))
    print()
    print("Max value difference between VI and PI:", np.max(np.abs(valueVi - valuePi)))
    print("Policies exactly equal:", np.array_equal(policyVi, policyPi))
    print("-" * 60)
    print()

    return valueVi, policyVi, viIterations, viTime, valuePi, policyPi, piIterations, piTime, piEvaluationIterations


periodicResults = solvePeriodicInventory()
homogeneousHighDemandResults = solveHomogeneousHighDemandInventory()

periodicValueVi = periodicResults[0]
periodicPolicyVi = periodicResults[1]
periodicValuePi = periodicResults[4]
periodicPolicyPi = periodicResults[5]

homogeneousValueVi = homogeneousHighDemandResults[0]
homogeneousPolicyVi = homogeneousHighDemandResults[1]
homogeneousValuePi = homogeneousHighDemandResults[4]
homogeneousPolicyPi = homogeneousHighDemandResults[5]

plt.figure(figsize=(9, 5))
plt.plot(stateGrid, periodicValueVi[0], label="Periodic phase 0 value (VI)")
plt.plot(stateGrid, periodicValueVi[1], label="Periodic phase 1 value (VI)")
plt.plot(stateGrid, homogeneousValueVi, "--", label="Homogeneous high-demand value (homogeneous VI)")
plt.xlabel("Inventory state")
plt.ylabel("Optimal value")
plt.title("Inventory Problem: Value Functions from VI")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("inventory_value_comparison_vi.png", dpi=300)
plt.show()

plt.figure(figsize=(9, 5))
plt.plot(stateGrid, periodicPolicyVi[0], label="Periodic phase 0 policy (VI)")
plt.plot(stateGrid, periodicPolicyVi[1], label="Periodic phase 1 policy (VI)")
plt.plot(stateGrid, homogeneousPolicyVi, "--", label="Homogeneous high-demand policy (homogeneous VI)")
plt.xlabel("Inventory state")
plt.ylabel("Optimal order quantity")
plt.title("Inventory Problem: Policy Functions from VI")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("inventory_policy_comparison_vi.png", dpi=300)
plt.show()

plt.figure(figsize=(9, 5))
plt.plot(stateGrid, periodicValuePi[0], label="Periodic phase 0 value (PI)")
plt.plot(stateGrid, periodicValuePi[1], label="Periodic phase 1 value (PI)")
plt.plot(stateGrid, homogeneousValuePi, "--", label="Homogeneous high-demand value (homogeneous PI)")
plt.xlabel("Inventory state")
plt.ylabel("Optimal value")
plt.title("Inventory Problem: Value Functions from PI")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("inventory_value_comparison_pi.png", dpi=300)
plt.show()

plt.figure(figsize=(9, 5))
plt.plot(stateGrid, periodicPolicyPi[0], label="Periodic phase 0 policy (PI)")
plt.plot(stateGrid, periodicPolicyPi[1], label="Periodic phase 1 policy (PI)")
plt.plot(stateGrid, homogeneousPolicyPi, "--", label="Homogeneous high-demand policy (homogeneous PI)")
plt.xlabel("Inventory state")
plt.ylabel("Optimal order quantity")
plt.title("Inventory Problem: Policy Functions from PI")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("inventory_policy_comparison_pi.png", dpi=300)
plt.show()

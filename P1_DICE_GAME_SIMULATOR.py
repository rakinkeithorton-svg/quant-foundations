"""
Dice Game Simulator 
-------------------
Game rules:-
-We bet $1 every round
-Roll two fair six-sided dice and add them
-Sum of 7, win $2 profit
-Sum of 2 or 12, win $5 profit
-Anything else, lose $1 bet
"""

import math
import random

BET=1
N_ROUNDS=100000

#Part1:the game

def roll_dice():
    return random.randint(1,6)+random.randint(1,6)

def play_round():
    total=roll_dice()
    if total==7 :
        return 2
    elif total in (2,12):
        return 5
    else:
        return -BET
    
#Part2:the simulation

def simulate(n_rounds):
        
    results=[]
    for _ in range(n_rounds):
        results.append(play_round())
        
    mean=sum(results)/n_rounds
    variance=sum((r-mean)**2 for r in results)/(n_rounds-1)
    std_error=math.sqrt(variance/n_rounds)
    return mean,std_error
    
def simulate_with_checkpoints(n_rounds,checkpoints):
    
    total=0
    for i in range(1,n_rounds+1):
        total+=play_round()
        if i in checkpoints :
            print(f"after {i:>7,} rounds: average = {total/i:+.4f}")    

#Part3:expected value

def theoretical_ev():
    ev=0.0
    for d1 in range(1,7):
        for d2 in range(1,7):
            total=d1+d2
            if total==7:
                profit=2
            elif total in (2,12):
                profit=5
            else:
                profit=-BET
            ev+=profit*(1/36)
    return ev

#Part4:main

if __name__ == "__main__":
    random.seed(42)
    hand_ev=(6*2+2*5+28*-1)/36
    
    print("Convergence:")
    simulate_with_checkpoints(N_ROUNDS,{10,100,1000,10000,100000})
    mean, se = simulate(N_ROUNDS)
    print(f"\nHand-calculated EV : {hand_ev:+.4f}")
    print(f"Code-enumerated EV : {theoretical_ev():+.4f}")
    print(f"Simulated average  : {mean:+.4f}  (+/- {se:.4f})")
    print(f"Difference         : {abs(mean - hand_ev):.4f}")
 
    within = abs(mean - hand_ev) < 2 * se
    print("Within 2 standard errors of EV?", "YES" if within else "NO")
    print(f"Expected total after {N_ROUNDS:,} rounds: {hand_ev * N_ROUNDS:+,.0f}")
                
                                        
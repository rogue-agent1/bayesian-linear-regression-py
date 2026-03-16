#!/usr/bin/env python3
"""Bayesian linear regression — conjugate Normal-Inverse-Gamma prior."""
import math

def bayesian_lr(X, y, alpha=1.0, beta=1.0):
    """X = list of feature vectors, y = targets. Returns posterior mean and precision."""
    n, d = len(X), len(X[0])
    # Prior: w ~ N(0, alpha^-1 I)
    # Posterior: w | X, y ~ N(m, S)
    # S^-1 = alpha*I + beta*X^T X
    # m = beta * S * X^T y
    XtX = [[sum(X[k][i]*X[k][j] for k in range(n)) for j in range(d)] for i in range(d)]
    Xty = [sum(X[k][i]*y[k] for k in range(n)) for i in range(d)]
    # S_inv = alpha*I + beta*XtX
    S_inv = [[alpha*(1 if i==j else 0)+beta*XtX[i][j] for j in range(d)] for i in range(d)]
    # Solve S_inv * m = beta * Xty via simple 2x2 or general
    if d == 1:
        m = [beta*Xty[0]/S_inv[0][0]]
    elif d == 2:
        det = S_inv[0][0]*S_inv[1][1]-S_inv[0][1]*S_inv[1][0]
        m = [(S_inv[1][1]*beta*Xty[0]-S_inv[0][1]*beta*Xty[1])/det,
             (-S_inv[1][0]*beta*Xty[0]+S_inv[0][0]*beta*Xty[1])/det]
    else:
        # Gaussian elimination
        aug = [S_inv[i][:]+[beta*Xty[i]] for i in range(d)]
        for col in range(d):
            mr = max(range(col,d), key=lambda r: abs(aug[r][col]))
            aug[col],aug[mr]=aug[mr],aug[col]
            for row in range(col+1,d):
                f=aug[row][col]/aug[col][col]
                for j in range(col,d+1): aug[row][j]-=f*aug[col][j]
        m=[0]*d
        for i in range(d-1,-1,-1):
            m[i]=aug[i][d]
            for j in range(i+1,d): m[i]-=aug[i][j]*m[j]
            m[i]/=aug[i][i]
    return m, S_inv

def main():
    X = [[1,x] for x in range(10)]
    y = [2+3*x+0.1 for _,x in X]
    m, _ = bayesian_lr(X, y)
    print(f"Posterior mean: intercept={m[0]:.4f}, slope={m[1]:.4f}")

if __name__ == "__main__": main()

# Constrained optimization in Optimization Lab

Mohammad Azimi, Methods of Optimization and Decision Making, SPbPU

## Live demonstration

### 1. Introduce the program

> Our earlier project compared gradient descent, Newton, BFGS and Broyden on unconstrained problems. I extended the same desktop program to solve small linear programs. Today I will show three methods and how I checked their results.

Open **Linear programming**, select **Load default example**, then show **Forms → General**.

> This example has three decision variables. The first two are nonnegative, and the third is free to be positive or negative. There are three inequalities and one equality. The structure follows the assignment, and we chose the coefficients. Changing any coefficient updates the mathematical forms.

### 2. Show the forms and solve both problems

Under **Forms**, show **Symmetrical**, **Canonical**, **Original dual** and **Dual canonical**. Then run **Extreme points → Solve primal and dual**.

> In symmetrical form, every constraint is an inequality and every variable is nonnegative. I split the free variable into a positive component minus a negative component. In canonical form, I add a slack variable to every less-than-or-equal row and retain the original equality. The resulting primal matrix has four rows and seven columns.
>
> I form the dual from the general model. The original matrix becomes its transpose, the original right-hand side becomes the dual objective, and the original equality gives a free dual variable.
>
> I select four columns at a time, so there are thirty-five candidate bases. I check the determinant and solve each nonsingular square system with NumPy. I set the non-basic variables to zero and check the full canonical solution. Of the thirty-five primal bases, eight are feasible. They produce five distinct canonical solutions and four genuine vertices after reconstruction.

Select a basis in the table and show its system, basic coordinates and residual.

> I used NumPy's direct solver because the basis is a small full-rank square matrix. It solves the system using LU factorization and avoids computing a whole inverse. In the comparison tab, the primal optimum is at zero, five and seven. The dual optimum is at two point five, zero, zero and minus zero point five. Both objective values are twenty-nine, so the duality gap is zero.

### 3. Show the exterior penalty

Open **Exterior penalty → Solve primal and dual**, then choose the convergence plot.

> Each outer stage adds a quadratic penalty to the minimization objective. I square only the positive part of an inequality violation. I square the full equality residual, because either sign means the equality is violated. The squared terms give a continuous gradient. I warm-start BFGS from the last inner solution and multiply the penalty coefficient by ten after each unfinished stage.
>
> The lecturer's stopping test is that the weighted penalty is below the outer tolerance. I also verify that the inner solver has converged and that the maximum constraint residual is small. The final primal objective is about twenty-nine point zero zero zero zero zero zero three four. The dual objective is about twenty-eight point nine nine nine nine nine nine three four. The primal approximation can exceed twenty-nine because it still has a small constraint violation.

### 4. Show the optional interior barrier

Open **Interior barrier → Solve modified primal**. Show **Forms → Modified primal** and return to the comparison tab.

> For the interior method I remove the equality and solve only the modified primal. The logarithm needs every slack to be positive. My Phase I problem finds a point with positive slack in all inequalities and variable bounds. I decrease the barrier coefficient after each unfinished stage and cap each line-search step so the accepted point stays strictly inside the domain.
>
> The modified problem has a different reference optimum, ninety-four over three. The barrier objective in the original maximization scale approaches that value from the feasible side. In my run the final value is about thirty-one point three three three three three three zero three and the minimum slack is about four point three times ten to the minus eight.

### 5. Conclude with validation

> The exact-basis method gives the reference values and the geometry. The penalty methods show how an optimization method for unconstrained problems can handle constraints through auxiliary objectives. I checked the three reference objectives against HiGHS. I also tested different coefficients, a free variable with a negative solution, redundant equations, infeasibility and unboundedness.

Open **Comparison** and point to objective error and maximum residual. If asked to enter another model, change the first objective coefficient from 4 to 3, then click **Run all tasks**. The app invalidates the old results after the edit.

## Questions and short answers

**1. What is the difference between general, symmetrical and canonical forms?**

The general form preserves the original relations and signs. The symmetrical form has inequalities and nonnegative variables. The canonical form has equations and nonnegative variables.

**2. How do you handle a free variable?**

I write it as the difference of two nonnegative variables and substitute that expression in the objective and each constraint.

**3. How do you construct the dual?**

I reverse the objective sense, transpose the matrix and exchange the objective and right-hand-side vectors. The primal row relations determine the dual variable signs. The primal variable signs determine the dual relations.

**4. Why start from the original general form?**

It gives one dual variable per original constraint. The dual of the transformed form can contain extra variables or relations caused by the reformulation.

**5. How many candidate bases are there?**

There are $\binom{7}{4}=35$ in the primal. I choose four columns from the seven canonical columns.

**6. Why check the determinant?**

A nonzero determinant means the square system has a unique basic solution in exact arithmetic. I also use rank and condition checks in floating-point arithmetic.

**7. Why use NumPy's linear solver?**

It uses a direct LU-based solve for a small dense square system. Forming an inverse adds unnecessary work. Cramer's rule needs several determinants. Least squares is useful for a different problem, and iterative solvers are mainly useful when forming or factoring a large system is expensive.

**8. Why set the non-basic variables to zero?**

This fixes the variables outside the basis at their lower bounds and leaves a square system for the basic variables.

**9. How do you verify feasibility?**

I check that each canonical variable is nonnegative within tolerance and that the full equality system has a small residual.

**10. Why is a feasible basic solution insufficient for a finite optimum?**

The objective can still improve indefinitely along a feasible ray. I run a second enumeration on a normalized recession system to check for such a direction.

**11. What is strong duality?**

When the primal has a finite optimum, the dual has an optimum with the same objective value.

**12. Why do the primal and dual results agree here?**

Both reference points are feasible and achieve the same value of twenty-nine. The complementary slackness products are zero.

**13. What is the main idea of exterior penalty?**

I solve a sequence of unconstrained auxiliary problems. Each auxiliary objective adds a cost for violating constraints.

**14. Why use exponent two?**

A squared positive part has a continuous first derivative at zero. A squared equality residual also penalizes violations of either sign.

**15. Why increase the penalty coefficient?**

Each increase makes a given violation more expensive and drives the minimizers toward feasibility when the subproblems are solved accurately.

**16. Why can a primal penalty approximation exceed the true optimum?**

The approximation can lie just outside the feasible set. A point outside the set may have a larger original maximization objective.

**17. Which inner solver did you choose?**

I used our existing BFGS with safeguarded Armijo steps. Newton also works on the default barrier problem. BFGS handled the edited example's ill-conditioned barrier subproblem.

**18. What are inner and outer iterations?**

An outer iteration sets one penalty or barrier coefficient. Inner iterations solve the corresponding auxiliary problem with that coefficient fixed.

**19. How do exterior and interior penalties differ?**

Exterior iterates can violate constraints as the coefficient grows. Barrier iterates stay strictly feasible as the coefficient shrinks.

**20. Why start the barrier strictly inside the feasible set?**

Every inequality slack is an argument of a logarithm. A nonpositive slack is outside the domain of the auxiliary objective.

**21. Why decrease the barrier coefficient?**

It reduces the influence of the logarithmic terms. For this convex model, the estimate for a well-solved stage is the number of barrier terms times the coefficient.

**22. Why remove the equality for Task 3?**

The assignment uses a logarithmic barrier for inequalities in the original coordinates. The equality leaves no full-dimensional interior in those coordinates.

**23. Why are the original and modified reference values different?**

Removing the equality enlarges the feasible set. The modified optimum at $(0,22/3,14/3)$ was unavailable in the original problem.

**24. What happens when the LP is infeasible?**

The program reports infeasible if the equality system is inconsistent or the completed enumeration finds no feasible basic solution.

**25. What happens when the objective is unbounded?**

The program reports unbounded and identifies an improving recession direction. The finite objective field stays empty.

**26. Can the program solve a user-defined model?**

Yes. In the desktop app I can change the three variables' objective coefficients and signs, the four rows and the optimization sense. The JSON command accepts other small dimensions.

**27. What is the main computational limitation?**

The number of bases is a binomial coefficient. It grows quickly with problem size, and ill-conditioned equations require a numerical failure status when we cannot certify the result.

**28. How did you validate the results?**

I checked the analytic default solutions, compared every default reference with HiGHS, tested gradients by finite differences and verified strict feasibility of all accepted barrier iterates. I also executed the old and new tests and demonstrated the desktop workflow with edited coefficients.

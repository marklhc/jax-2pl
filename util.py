import jax
from jax.flatten_util import ravel_pytree


def ravelize_function(f, pytree):
    """
    Takes a function that accepts a PyTree and a PyTree,
    and produces a function that accepts a flat array.
    """
    # note: ravel_pytree is only really safe when we
    # know all the dtypes are the same. See
    # https://jax.readthedocs.io/en/latest/_autosummary/jax.flatten_util.ravel_pytree.html
    # This is usually true in stats models
    _, unravel = ravel_pytree(pytree)
    return lambda x: f(unravel(x))


# version that assumes data is closed over in
# the passed-in functions.
# Could easily change to pass data later
def make_log_density(
    log_prior,
    log_likelihood,
    constrain_parameters=lambda **x: (x, 0.0),
):
    """
    Make a log_density function from a log_prior, log_likelihood,
    and (optionally) a function to constrain parameters.

    Parameters
    ----------
    log_prior : function
        This function will be passed the parameters
        by name, and should return the log of the prior density.
    log_likelihood : function.
        This function will be passed the parameters
        by name, and should return the log of the likelihood.
    constrain_parameters : function | None
        This function will be passed the unconstrained parameters by
        name, and should return the constrained parameters as a dictionary
        and the log determinant of the Jacobian of the transformations.

        By default, this is the identity.
    pytree_for_unflattening : PyTree | None
        If provided, this should be a PyTree that specifies the
        structure of the dictionary that constrain_parameters accepts
        as input. The resulting log_density function will be defined
        to accept a flat array of parameters, and will un-ravel them
        using this PyTree before passing them to constrain_parameters.

    Returns
    -------
    function
        A function that computes the log density of the model.
    """

    @jax.jit
    def log_density(unc_params):
        params, log_det_jac = constrain_parameters(**unc_params)
        return log_det_jac + log_prior(**params) + log_likelihood(**params)

    return log_density


# similar to a solution found at https://github.com/jax-ml/jax/discussions/9508#discussioncomment-2144076,
# but uses ravel_pytree to avoid needing to split the key
def init_random_uniform(target, rng_key, radius=2):
    """
    Given a tree and a random key, return a tree with the same structure
    but with each leaf replaced by a random uniform value in the range [-radius, radius].
    """
    d, unravel = ravel_pytree(target)
    uniforms = jax.random.uniform(rng_key, shape=d.shape, minval=-radius, maxval=radius)
    return unravel(uniforms)

"""Run all stages with one resolved configuration."""

from amortized_molgen.workflow.cvae import train_cvae
from amortized_molgen.workflow.dataset import preprocess
from amortized_molgen.workflow.evaluation import evaluate
from amortized_molgen.workflow.generation import generate
from amortized_molgen.workflow.student import train_student
from amortized_molgen.workflow.surrogates import train_surrogates
from amortized_molgen.workflow.teacher import optimize


def run(config, *, functions=None):
    """Preprocess a user CSV, train all models, then generate and evaluate."""
    dataset = preprocess(config, functions=functions)
    cvae = train_cvae(config, dataset=dataset, functions=functions)
    surrogates = train_surrogates(
        config, dataset=dataset, cvae=cvae, functions=functions
    )
    pairs = optimize(
        config, dataset=dataset, cvae=cvae, surrogates=surrogates, functions=functions
    )
    student = train_student(config, dataset=dataset, pairs=pairs, functions=functions)
    attempts = generate(
        config, cvae=cvae, student=student, surrogates=surrogates, functions=functions
    )
    return evaluate(config, attempts, functions=functions)

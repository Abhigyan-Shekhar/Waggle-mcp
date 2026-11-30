# A two-week on-call handoff pilot

Pick one repository and two people who rotate on call. Can the incoming engineer use a fresh agent session to find the team's current rollback decision, explain why it changed, and open the merged PR that authorized it?

**The price hypothesis is $500 per team for two weeks of founder assistance on Waggle Core.** The proposed service includes one setup session in the team's environment, help preparing six source-linked handoffs, and a closeout scorecard for the tech lead. This is a trial design for testing willingness to pay. Waggle Plus is still in development. [Commercial status](commercial.md)

To discuss trying this with two engineers, describe one recurring handoff in general terms. The interest form is public. [Register pilot interest](https://github.com/Abhigyan-Shekhar/Waggle-mcp/issues/new?template=team_pilot.yml)

## Rehearse locally

From the Waggle source checkout with a Python virtual environment active, run

```sh
python -m pip install -e .
python examples/team_handoff.py
```

The example hands a synthetic offline-storage decision from Field Engineering to Support Engineering. Inspect the decision and its citation before answering the publication prompt. Press Enter to decline, or enter `y` to see the receiving team import and recall it. The example uses temporary local stores.

## Hand off a rollback decision

1. **Outgoing engineer.** Find the merged PR for a rollback decision. Draft the current rule, the reason it changed, and a permanent PR link. Review each claim against the PR and check for later changes. Keep the incoming engineer's first look at the answer for the timed trial.
2. **Outgoing engineer.** Copy only the reviewed claims and source links into a dedicated, empty publication store. Keep chats and raw incident logs in their original store. Export the publication store to an `.abhi` file, inspect the export, and transfer it through the team's approved channel.
3. **Incoming engineer.** Import the file into a separate local store. In a fresh chat, ask “When do we roll back this release, and why?” Record the answer, then open the cited PR using your own repository access. Return a correction if the source disagrees. The outgoing engineer can review and send an updated copy.

A recipient can retain an exported copy after a correction or access revocation. For a live shared workspace, run the documented Neo4j-backed server behind HTTPS. Give the outgoing engineer a writer key and the incoming engineer a read-only key in the same tenant. Both can query the same project, while a separate tenant can reuse the project name independently. Project labels organize records within a tenant. [Production deployment](deployment/production.md) · [Security model](security/security-model.md)

## Decide whether to renew

In week one, select six comparable historical rollback cases. Record the expected rule, rationale and PR for each. Randomly assign three to normal repository search and three to the same search with the reviewed handoff. In week two, run each case once in a fresh chat with the same agent, repository access and time budget.

Time each trial from the question to a checked PR. A handoff succeeds when the engineer gives the current rule and rationale and opens a PR supporting both. Log stale answers, missing sources, and preparation time per assisted case.

One proposed renewal threshold is three correct assisted handoffs, a lower median time than baseline after adding preparation time, and a lead willing to pay for a second cycle. Pause for any disclosure of unreviewed content. If the threshold is missed, end the trial and keep the scorecard.

Company Brain's public synthetic fixture demonstrated selected sharing, separate review, and recall in a fresh conversation. Its receipt informed this handoff design. [Company Brain team verification](https://github.com/Abhigyan-Shekhar/bigyahu-brain/blob/5745899159a7d7b4e62896db278c671044067c76/docs/application-team-verification.json)

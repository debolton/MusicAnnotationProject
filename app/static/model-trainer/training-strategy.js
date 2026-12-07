window.ModelTrainingStrategy = {
  refresh_incumbent: {
    label: 'Refresh incumbent',
    description: 'Initialise from the frozen incumbent checkpoint and train a challenger against the selected immutable release.'
  },
  foundation: {
    label: 'Foundation checkpoint',
    description: 'Initialise from the selected foundation checkpoint when architecture or task-family changes require it.'
  },
  scratch: {
    label: 'Train from scratch',
    description: 'Use only for a deliberately commissioned architecture experiment with an explicit checkpoint and architecture label.'
  }
};
